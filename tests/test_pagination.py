"""Check page breaks with a deterministic stroke cache.

Copyright 2026 Scrawler MCP contributors.
"""

import unittest
from typing import TYPE_CHECKING, Unpack, override

from scrawler_mcp.domain.content import Figure, Part, Row
from scrawler_mcp.domain.document import Block
from scrawler_mcp.domain.ink import InkCache
from scrawler_mcp.domain.layout import MIN_SIZE_FACTOR, PaginationPlan
from scrawler_mcp.render.layout import FitError, layout
from scrawler_mcp.render.paginate import PaginationOptions, paginate
from tests.checks import equal, raises, require

if TYPE_CHECKING:
    from scrawler_mcp.domain.document import BlockRole


class PaginationTests(unittest.TestCase):
    """Check page boundaries across seeds and size limits."""

    @override
    def setUp(self) -> None:
        self.seed = 42
        self.margin = 6
        self.cache = InkCache.model_validate({
            "items": {
                "text": {"word": [{"width": 30, "height": 18, "baseline": 12}]}
            }
        })
        self.row = Row((Part("text", "word"),), break_before=True)

    def blocks(self, count: int, rows: int = 4) -> list[Block]:
        """Build equal-sized calculation blocks.

        Returns:
            Numbered blocks for the pagination test.

        """
        return [
            Block(f"B{i}", "calculation", (self.row,) * rows)
            for i in range(count)
        ]

    def paginate(
        self, blocks: list[Block], **options: Unpack[PaginationOptions]
    ) -> PaginationPlan:
        """Apply the fixture settings to a pagination request.

        Returns:
            The chosen page plan.

        """
        return paginate(blocks, self.cache, self.seed, self.margin, **options)

    def test_auto_prefers_full_size_and_balances_remaining_content(
        self,
    ) -> None:
        """Balance the pages before reducing the handwriting size."""
        blocks = self.blocks(13)
        plan = self.paginate(blocks, check_seeds=1)
        pages = [page.blocks for page in plan.document.pages]
        equal(len(pages), 2)
        equal((plan.scale.size_factor, plan.scale.density), (1.0, 1.0))
        require(abs(len(pages[0]) - len(pages[1])) <= 1)
        equal([block for page in pages for block in page], blocks)

    def test_exact_count_uses_one_size_and_density_for_all_checked_seeds(
        self,
    ) -> None:
        """Apply the same size and density to all checked seeds."""
        blocks = self.blocks(12)
        plan = self.paginate(blocks, page_count=1, check_seeds=3)
        equal([list(page.blocks) for page in plan.document.pages], [blocks])
        require(plan.scale.size_factor < 1.0)
        require(plan.scale.size_factor >= MIN_SIZE_FACTOR)
        primary = self.paginate(blocks, page_count=1)
        equal(primary.document, plan.document)
        require(primary.scale.size_factor > plan.scale.size_factor)
        with raises(FitError):
            for seed in range(self.seed + 1, self.seed + 4):
                layout(
                    plan.document,
                    self.cache,
                    seed,
                    self.margin,
                    fixed=primary.scale,
                )
        for seed in range(self.seed, self.seed + 4):
            placed, exported_size = layout(
                plan.document, self.cache, seed, self.margin, fixed=plan.scale
            )
            equal(exported_size, plan.scale.size_factor)
            equal(placed[0].density, plan.scale.density)

    def test_exact_count_respects_the_configured_floor(self) -> None:
        """Respect the minimum scale for an exact page count."""
        with raises(
            FitError,
            r"exactly 1 A4 pages at size factor 0\.99.*seed 42, block",
        ):
            self.paginate(self.blocks(12), page_count=1, min_size_factor=0.99)

    def test_unbreakable_task_number_stays_with_its_content(self) -> None:
        """Keep a task heading with the following content."""
        heading = Block(
            "Heading", "setup", (Row((Part("text", "word"),), number=True),)
        )
        blocks = [heading, *self.blocks(2)]
        plan = self.paginate(blocks, page_count=2)
        equal(
            [list(page.blocks) for page in plan.document.pages],
            [blocks[:2], blocks[2:]],
        )
        with raises(FitError, r"at most 2 groups"):
            self.paginate(blocks, page_count=3)

    def test_full_width_figure_survives_as_its_own_page(self) -> None:
        """Allow a full-width figure to occupy a separate sheet."""
        before, after = self.blocks(2)
        figure = Figure(
            "F",
            "Picture",
            after="block_start",
            side="full",
            width_pct=100,
            height_mm=280,
        )
        picture = Block(id="Picture", role="figure", figure=figure)
        plan = self.paginate([before, picture, after])
        equal(
            [list(page.blocks) for page in plan.document.pages],
            [[before], [picture], [after]],
        )
        placed, _ = layout(
            plan.document, self.cache, self.seed, self.margin, fixed=plan.scale
        )
        equal(placed[1].diagrams, [(6, 6, 204, 286)])
        require(not placed[1].rows)

    def test_continuation_does_not_override_an_equally_balanced_natural_break(
        self,
    ) -> None:
        """Prefer a natural break when both layouts are balanced."""
        roles: tuple[BlockRole, ...] = (
            "setup",
            "continuation",
            "continuation",
            "calculation",
        )
        blocks = [
            Block(f"B{i}", role, (self.row,) * 2)
            for i, role in enumerate(roles)
        ]
        plan = self.paginate(blocks, page_count=2)
        equal(
            [list(page.blocks) for page in plan.document.pages],
            [blocks[:3], blocks[3:]],
        )


if __name__ == "__main__":
    unittest.main()
