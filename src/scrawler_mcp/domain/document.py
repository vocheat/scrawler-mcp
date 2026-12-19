"""Compose source blocks into pages and count handwriting variants.

Copyright 2026 Scrawler MCP contributors.
"""

from collections import Counter
from collections.abc import Iterator
from typing import Annotated, Literal, Self

from pydantic import BaseModel, Field, model_validator
from pydantic.dataclasses import dataclass

from .content import VALUE, Figure, Identifier, Part, PartKind, Row

MAX_VARIANTS = 4
BlockRole = Literal[
    "setup", "calculation", "generalization", "continuation", "figure"
]


@dataclass(frozen=True, config=VALUE)
class Block:
    """A complete marked block with its resolved figure, if present."""

    id: Identifier
    role: BlockRole
    rows: tuple[Row, ...] = ()
    task: str = ""
    figure: Figure | None = None
    kind: Literal["block"] = "block"

    def __post_init__(self) -> None:
        """Check numbering and figure placement.

        Raises:
            ValueError: Rows or anchors contradict the block role.

        """
        if self.role == "figure":
            if (
                not self.figure
                or self.figure.side != "full"
                or self.figure.after != "block_start"
            ):
                msg = (
                    f"figure block {self.id!r} needs a full-width figure "
                    "with after=block_start"
                )
                raise ValueError(msg)
        elif not self.rows:
            msg = f"empty block {self.id!r}"
            raise ValueError(msg)
        if any(row.number for row in self.rows[1:]) or (
            self.starts_number and self.role != "setup"
        ):
            msg = "A task number must start a setup block"
            raise ValueError(msg)
        if self.figure:
            if self.figure.anchor != self.id:
                msg = (
                    f"figure {self.figure.id!r} must anchor to block "
                    f"{self.id!r}"
                )
                raise ValueError(msg)
            if self.figure.after == "task_number" and not self.starts_number:
                msg = (
                    f"figure {self.figure.id!r} uses after=task_number, "
                    f"but block {self.id!r} does not start with a task "
                    "number line"
                )
                raise ValueError(msg)

    @property
    def starts_number(self) -> bool:
        """Whether the block begins with an exercise number."""
        return bool(self.rows) and self.rows[0].number


@dataclass(frozen=True, config=VALUE)
class LegacyText:
    """Keep old exercise headings and aside paragraphs distinct."""

    kind: Literal["body", "number"]
    rows: Annotated[tuple[Row, ...], Field(min_length=1)]
    aside: bool = False

    def __post_init__(self) -> None:
        """Keep exercise numbers out of ordinary paragraphs.

        Raises:
            ValueError: An exercise number appears outside a heading.

        """
        if self.kind == "number":
            if len(self.rows) != 1 or not self.rows[0].number or self.aside:
                msg = "An exercise number requires a single heading row"
                raise ValueError(msg)
        elif any(row.number for row in self.rows):
            msg = "Exercise numbers need their own block"
            raise ValueError(msg)


@dataclass(frozen=True, config=VALUE)
class DiagramStart:
    """Start a fixed-height reservation in the legacy format."""

    height: Annotated[float, Field(ge=20, le=150)]
    kind: Literal["diagram_start"] = "diagram_start"


@dataclass(frozen=True, config=VALUE)
class DiagramEnd:
    """Resume full-width layout after a legacy diagram."""

    kind: Literal["diagram_end"] = "diagram_end"


LegacyBlock = Annotated[
    LegacyText | DiagramStart | DiagramEnd, Field(discriminator="kind")
]
PageBlock = Block | LegacyBlock


class LegacyPage(BaseModel, frozen=True, strict=True, extra="forbid"):
    """A legacy page with paired diagram markers."""

    blocks: Annotated[tuple[LegacyBlock, ...], Field(min_length=1)]

    @model_validator(mode="after")
    def check_diagrams(self) -> Self:
        """Reject missing, nested or unmatched diagram markers.

        Returns:
            The validated page.

        Raises:
            ValueError: Diagram markers are nested or unpaired.

        """
        diagram = False
        for block in self.blocks:
            if isinstance(block, DiagramStart):
                if diagram:
                    msg = "Nested diagrams are unsupported"
                    raise ValueError(msg)
                diagram = True
            elif isinstance(block, DiagramEnd):
                if not diagram:
                    msg = "Missing diagram opening marker"
                    raise ValueError(msg)
                diagram = False
            elif diagram and (block.aside or block.kind == "number"):
                msg = "Exercise number or aside inside a diagram"
                raise ValueError(msg)
        if diagram:
            msg = "Unclosed diagram"
            raise ValueError(msg)
        return self


class Page(BaseModel, frozen=True, strict=True, extra="forbid"):
    """One A4 sheet with page-local block and figure identifiers."""

    id: Identifier | None = None
    blocks: Annotated[tuple[Block, ...], Field(min_length=1)]

    @model_validator(mode="after")
    def unique_ids(self) -> Self:
        """Prevent ambiguous anchors on a single page.

        Returns:
            The page with unambiguous anchors.

        Raises:
            ValueError: A block or figure ID occurs twice.

        """
        blocks = set()
        figures = set()
        for block in self.blocks:
            if block.id in blocks:
                msg = f"duplicate block id {block.id!r}"
                raise ValueError(msg)
            blocks.add(block.id)
            if block.figure:
                if block.figure.id in figures:
                    msg = f"duplicate figure id {block.figure.id!r}"
                    raise ValueError(msg)
                figures.add(block.figure.id)
        return self


class Document[P: Page | LegacyPage](
    BaseModel, frozen=True, strict=True, extra="forbid"
):
    """An ordered sequence of sheets from one or more files."""

    pages: Annotated[tuple[P, ...], Field(min_length=1)]

    def parts(self) -> Iterator[Part]:
        """Yield fragments in reading order, skipping layout markers.

        Yields:
            Each text or math fragment in source order.

        """
        for page in self.pages:
            for block in page.blocks:
                if isinstance(block, (Block, LegacyText)):
                    for row in block.rows:
                        yield from row.parts

    def ink_requests(self) -> dict[tuple[PartKind, str], int]:
        """Count distinct variants in order of first use.

        Returns:
            Variant counts keyed by fragment kind and text.

        """
        counts: Counter[tuple[PartKind, str]] = Counter()
        for part in self.parts():
            counts[part.kind, part.text] += 1
            for alternative in part.continuation:
                counts.setdefault(("math", alternative), 0)
        return {
            key: min(MAX_VARIANTS, count or 1) for key, count in counts.items()
        }
