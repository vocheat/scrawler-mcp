"""Choose A4 page breaks from measured handwriting and figure geometry.

Copyright 2026 Scrawler MCP contributors.
"""

from collections.abc import Iterator, Sequence
from dataclasses import dataclass
from typing import TypedDict, Unpack

from scrawler_mcp.domain.document import Block, Document, Page
from scrawler_mcp.domain.ink import InkCache
from scrawler_mcp.domain.layout import (
    MIN_DENSITY,
    MIN_SIZE_FACTOR,
    LayoutScale,
    PaginationPlan,
)
from scrawler_mcp.render.layout import (
    BASE_SCALE,
    PAGE_H,
    FitError,
    PageLayout,
    layout,
    validate_margin,
)

AUTO_MIN_SIZE_FACTOR = 0.84


def _sizes(minimum: float) -> Iterator[tuple[float, float]]:
    yield 1.0, 1.0
    yield 1.0, 0.83
    sizes = {
        minimum,
        *(step / 100 for step in range(76, 100) if step / 100 > minimum),
    }
    for size in sorted(sizes - {1.0}, reverse=True):
        density = 0.83 - (0.83 - MIN_DENSITY) * (1 - size) / (
            1 - MIN_SIZE_FACTOR
        )
        yield size, round(density, 4)


def _cut_penalty(previous: Block, following: Block) -> float:
    if following.role == "continuation":
        return 0.06
    if previous.task and following.task == previous.task:
        return 0.015
    return 0.0


def _place_block(
    pages: list[PageLayout], seeds: range, index: int, block: Block
) -> None:
    for seed, page in zip(seeds, pages, strict=True):
        try:
            page.block(index, block)
        except FitError as exc:
            message = f"seed {seed}, block {block.id}: {exc}"
            raise FitError(message) from exc


class PaginationOptions(TypedDict, total=False):
    """Optional constraints on page count, legibility and seed range."""

    page_count: int | None
    check_seeds: int
    min_size_factor: float | None


type Layer = dict[int, tuple[float, int]]


def _reconstruct(
    layers: list[Layer], blocks: list[Block]
) -> list[list[Block]]:
    pages = []
    end = len(blocks)
    for layer in reversed(layers[1:]):
        start = layer[end][1]
        pages.append(blocks[start:end])
        end = start
    return list(reversed(pages))


@dataclass(frozen=True)
class _Search:
    cache: InkCache
    seeds: range
    margin: float
    scale: LayoutScale
    page_count: int | None
    cuts: list[int]

    def pages(self, number: int) -> list[PageLayout]:
        metrics = (BASE_SCALE * self.scale.size_factor, self.scale.density)
        return [
            PageLayout(self.cache, number, seed, self.margin, metrics)
            for seed in self.seeds
        ]

    def empty_space(self, pages: list[PageLayout]) -> float:
        page_height = PAGE_H - 2 * self.margin
        total = 0.0
        for page in pages:
            bottom = max(
                page.bottom,
                max((box[3] for box in page.diagrams), default=0.0),
            )
            total += ((PAGE_H - self.margin - bottom) / page_height) ** 2
        return total / len(pages)


def _plan(
    blocks: list[Block], search: _Search
) -> tuple[list[list[Block]] | None, str]:
    layers: list[Layer] = [{0: (0.0, 0)}]
    cuts, page_count = search.cuts, search.page_count
    limit = page_count if page_count is not None else len(cuts) - 1
    legal_ends = set(cuts[1:])
    failure = "No fitting break between the source blocks."
    for number in range(1, limit + 1):
        previous = layers[-1]
        current: Layer = {}
        max_end = (
            cuts[-1 - (page_count - number)]
            if page_count is not None
            else cuts[-1]
        )
        for start, (cost, _) in previous.items():
            pages = search.pages(number)
            for index in range(start, max_end):
                block = blocks[index]
                try:
                    _place_block(pages, search.seeds, index - start, block)
                except FitError as exc:
                    failure = f"Page {number}, {exc}"
                    break
                end = index + 1
                if end not in legal_ends or (
                    page_count == number and end != len(blocks)
                ):
                    continue
                penalty = (
                    _cut_penalty(block, blocks[end])
                    if end < len(blocks)
                    else 0.0
                )
                score = cost + search.empty_space(pages) + penalty
                if end not in current or score < current[end][0]:
                    current[end] = score, start
        layers.append(current)
        if len(blocks) in current:
            return _reconstruct(layers, blocks), failure
        if not current:
            break
    return None, failure


def paginate(
    blocks: Sequence[Block],
    cache: InkCache,
    seed: int,
    margin: float,
    **options: Unpack[PaginationOptions],
) -> PaginationPlan:
    """Choose one scale and a page order that fit every seed.

    Returns:
        The document and its verified scale.

    Raises:
        FitError: The requested page count or scale cannot fit.
        ValueError: The pagination constraints are invalid.

    """
    page_count = options.get("page_count")
    check_seeds = options.get("check_seeds", 0)
    min_size_factor = options.get("min_size_factor")
    validate_margin(margin)
    if not isinstance(check_seeds, int) or check_seeds < 0:
        msg = "Check seed count must be a non-negative integer."
        raise ValueError(msg)
    if page_count is not None and (
        not isinstance(page_count, int) or page_count < 1
    ):
        msg = "Page count must be a positive integer."
        raise ValueError(msg)
    blocks = list(blocks)
    if not blocks:
        msg = "No blocks to paginate."
        raise ValueError(msg)
    if min_size_factor is None:
        min_size_factor = (
            AUTO_MIN_SIZE_FACTOR if page_count is None else MIN_SIZE_FACTOR
        )
    if not MIN_SIZE_FACTOR <= min_size_factor <= 1:
        msg = f"Minimum size factor must be {MIN_SIZE_FACTOR}\u20131."
        raise ValueError(msg)

    # A standalone task number stays with the following content.
    cuts = [
        i
        for i, block in enumerate(blocks[:-1], 1)
        if len(block.rows) != 1 or not block.starts_number
    ]
    cuts = [0, *cuts, len(blocks)]
    if page_count is not None and page_count >= len(cuts):
        msg = (
            f"Cannot fit exactly {page_count} A4 pages. The source has at "
            "most "
            f"{len(cuts) - 1} groups that can start a page."
        )
        raise FitError(msg)

    seeds = range(seed, seed + check_seeds + 1)
    failure = "No available page size."
    for size, density in _sizes(min_size_factor):
        pages, failure = _plan(
            blocks,
            _Search(
                cache,
                seeds,
                margin,
                LayoutScale(size, density),
                page_count,
                cuts,
            ),
        )
        if pages is not None:
            document = Document[Page](
                pages=tuple(
                    Page(id=f"{i:02}", blocks=tuple(page))
                    for i, page in enumerate(pages, 1)
                )
            )
            scale = LayoutScale(size, density)
            for trial_seed in seeds:
                layout(document, cache, trial_seed, margin, fixed=scale)
            return PaginationPlan(document, scale)

    target = f"exactly {page_count}" if page_count is not None else "automatic"
    msg = (
        f"Cannot fit {target} A4 pages at size factor {min_size_factor:g} "
        f"or higher. {failure}"
    )
    raise FitError(msg)
