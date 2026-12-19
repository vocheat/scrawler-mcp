"""Check the interaction of figures and handwriting.

Copyright 2026 Scrawler MCP contributors.
"""

import unittest

from scrawler_mcp.domain.content import Figure, Part, Row
from scrawler_mcp.domain.document import Block
from scrawler_mcp.domain.ink import InkCache
from scrawler_mcp.render.layout import DIAGRAM_CLEARANCE, FitError, PageLayout
from tests.checks import close, equal, raises, require

FIGURE_BOTTOM = 55
FULL_ROW_WORDS = 4


class FigureLayoutTests(unittest.TestCase):
    """Check text flow around reserved areas."""

    @staticmethod
    def layout(figure: Figure | None, count: int = 1) -> PageLayout:
        """Lay out sample rows around a figure.

        Returns:
            The resulting page.

        """
        item = {"width": 35, "height": 12, "baseline": 9}
        page = PageLayout(
            InkCache.model_validate({"items": {"text": {"word": [item]}}}),
            1,
            7,
            15,
            (0.3, 2),
        )
        rows = tuple(
            Row((Part("text", "word"),), break_before=True)
            for _ in range(count)
        )
        page.block(
            0,
            Block(
                figure.anchor if figure else "A",
                "setup",
                rows[:1],
                figure=figure,
            ),
        )
        if count > 1:
            page.block(1, Block("next", "calculation", rows[1:]))
        return page

    def test_seed_seven_preserves_row_geometry(self) -> None:
        """Keep angles, baselines and indentation stable for seed 7."""
        page = self.layout(None, 4)
        equal(
            [
                (row["angle"], row["baseline_mm"], row["indent_mm"])
                for row in page.rows
            ],
            [
                (-1.294, 17.875, 15.877),
                (-0.044, 27.478, 28.848),
                (-0.044, 33.297, 26.439),
                (-0.275, 38.879, 32.186),
            ],
        )

    def test_fixed_figure_does_not_push_next_block_below_it(self) -> None:
        """Let the next block share the band beside a fixed figure."""
        figure = Figure("F", "B", after="block_start", height_mm=45)
        page = self.layout(figure, 18)
        x0, y0, _x1, y1 = page.diagrams[0]
        next_rows = [row for row in page.rows if row["block"] == 1]
        require(next_rows[0]["bounds_mm"][1] < y1)
        require(next_rows[-1]["bounds_mm"][1] > y1)
        for row in next_rows:
            _left, top, right, bottom = row["bounds_mm"]
            if top < y1 and bottom > y0:
                require(right <= x0 - DIAGRAM_CLEARANCE + 0.001)
        page.verify()

    def test_short_text_geometry_is_unchanged_by_figure(self) -> None:
        """Preserve short rows when a figure does not obstruct them."""
        figure = Figure("F", "B", after="block_start", height_mm=45)
        plain = self.layout(None, 18)
        with_figure = self.layout(figure, 18)
        equal(plain.rows, with_figure.rows)
        equal(plain.bottom, with_figure.bottom)

    def test_auto_minimum_height_does_not_add_paragraph_spacing(self) -> None:
        """Keep paragraph spacing independent of figure height."""
        figure = Figure("F", "B", after="block_start", min_height_mm=40)
        with_figure = self.layout(figure, 4)
        equal(self.layout(None, 4).rows, with_figure.rows)
        _, top, _, bottom = with_figure.diagrams[0]
        close(bottom - top, 40)
        require(with_figure.bottom < bottom)
        with_figure.verify()

    def test_row_recovers_its_indent_and_contents_below_the_figure(
        self,
    ) -> None:
        """Restore the indent and full row below the figure."""
        cache = {
            "text": {
                "setup": [{"width": 45, "height": 30, "baseline": 20}],
                "word": [{"width": 35, "height": 12, "baseline": 6}],
                "phrase": [{"width": 80, "height": 12, "baseline": 6}],
            }
        }
        setup = Row((Part("text", "setup"),))
        first = Row((Part("text", "word"),), break_before=True)
        for width_pct, words in ((33, ("word",)), (60, ("phrase",) * 4)):
            with self.subTest(width_pct=width_pct):
                page = PageLayout(
                    InkCache.model_validate({"items": cache}),
                    1,
                    0,
                    15,
                    (0.3, 2),
                )
                figure = Figure(
                    "F",
                    "B",
                    after="block_start",
                    side="left",
                    width_pct=width_pct,
                    height_mm=16,
                )
                next_row = Row(
                    tuple(Part("text", word) for word in words),
                    break_before=True,
                )
                page.block(0, Block("B", "setup", (setup,), figure=figure))
                page.block(1, Block("next", "calculation", (first, next_row)))

                _, _, figure_right, figure_bottom = page.diagrams[0]
                first_left, first_top, _, _ = page.rows[1]["bounds_mm"]
                next_left, next_top, _, _ = page.rows[2]["bounds_mm"]
                require(first_left >= figure_right + DIAGRAM_CLEARANCE)
                require(first_top < figure_bottom)
                require(next_left < figure_right)
                close(next_top, figure_bottom)
                equal(
                    [row["text"] for row in page.rows],
                    ["setup", "word", " ".join(words)],
                )
                page.verify()

    def test_overlapping_figures_report_both_ids(self) -> None:
        """Include both figure IDs in overlap errors."""
        row = Row((Part("text", "word"),))
        first = Figure(
            "first", "A", after="block_start", side="left", height_mm=40
        )
        figures = (
            Figure(
                "second", "B", after="block_start", side="left", height_mm=40
            ),
            Figure(
                "second",
                "B",
                after="block_start",
                side="left",
                min_height_mm=0,
            ),
            Figure(
                "second",
                "B",
                after="block_start",
                side="right",
                width_pct=80,
                height_mm=40,
            ),
        )
        for second in figures:
            with self.subTest(figure=second):
                page = self.layout(first)
                with raises(FitError, "'first' and 'second' overlap"):
                    page.block(
                        1, Block("B", "calculation", (row,), figure=second)
                    )

    def test_disjoint_figures_on_opposite_sides_can_share_a_vertical_band(
        self,
    ) -> None:
        """Allow disjoint reservations at the same height."""
        row = Row((Part("text", "word"),))
        first = Figure(
            "first", "A", after="block_start", side="left", height_mm=40
        )
        second = Figure(
            "second", "B", after="block_start", side="right", height_mm=40
        )
        page = self.layout(first)
        page.block(1, Block("B", "calculation", (row,), figure=second))

        first_box, second_box = page.diagrams
        require(second_box[1] < first_box[3])
        require(first_box[2] < second_box[0])
        page.verify()

    @staticmethod
    def test_omit_empty_auto_figure_with_zero_minimum() -> None:
        """Omit a zero-height reservation without body text."""
        item = {"width": 35, "height": 12, "baseline": 9}
        page = PageLayout(
            InkCache.model_validate({"items": {"text": {"word": [item]}}}),
            1,
            7,
            15,
            (0.3, 2),
        )
        heading = Row((Part("text", "word"),), number=True)
        figure = Figure("F", "B", min_height_mm=0)
        page.block(0, Block("B", "setup", (heading,), figure=figure))
        equal(page.diagrams, [])
        page.verify()

    def test_long_rows_wrap_alongside_and_use_full_width_below(self) -> None:
        """Restore full width after wrapping beside a figure."""
        item = {"width": 128, "height": 12, "baseline": 9}
        row = Row(
            tuple(Part("text", str(i)) for i in range(4)), break_before=True
        )
        cache = {"text": {str(i): [item] for i in range(4)}}
        for side in ("left", "right"):
            with self.subTest(side=side):
                page = PageLayout(
                    InkCache.model_validate({"items": cache}),
                    1,
                    7,
                    15,
                    (0.3, 2),
                )
                figure = Figure(
                    "F", "B", after="block_start", side=side, height_mm=27
                )
                page.block(0, Block("B", "setup", (row,), figure=figure))
                page.block(1, Block("next", "calculation", (row,) * 6))
                page.verify()
                left, top, right, bottom = page.diagrams[0]
                alongside = [
                    r
                    for r in page.rows
                    if r["bounds_mm"][1] < bottom and r["bounds_mm"][3] > top
                ]
                below = [r for r in page.rows if r["bounds_mm"][1] >= bottom]
                require(any(r["block"] == 1 for r in alongside))
                require(
                    all(
                        len(r["text"].split()) < FULL_ROW_WORDS
                        for r in alongside
                    )
                )
                require(any(r["text"] == "0 1 2 3" for r in below))
                if side == "right":
                    require(any(r["bounds_mm"][2] > left for r in below))
                else:
                    require(any(r["bounds_mm"][0] < right for r in below))
                equal(
                    " ".join(r["text"] for r in page.rows).split(),
                    list("0123") * 7,
                )

    @staticmethod
    def test_formula_continuation_can_wrap_beside_figure() -> None:
        """Split a long formula into its continuation fragments."""
        item = {"height": 12, "baseline": 9}
        cache = {
            "math": {
                "a=b": [{**item, "width": 480}],
                "a": [{**item, "width": 300}],
                "=b": [{**item, "width": 325}],
            }
        }
        page = PageLayout(
            InkCache.model_validate({"items": cache}), 1, 7, 15, (0.3, 2)
        )
        figure = Figure("F", "B", after="block_start", height_mm=40)
        row = Row((Part("math", "a=b", continuation=("a", "=b")),))
        page.block(0, Block("B", "setup", (row,), figure=figure))
        equal([r["text"] for r in page.rows], ["a", "=b"])
        require(page.bottom < page.diagrams[0][3])
        page.verify()

    def test_full_width_figure_puts_its_caption_below_the_white_band(
        self,
    ) -> None:
        """Place the caption below a full-width reservation."""
        figure = Figure(
            "F",
            "B",
            after="block_start",
            side="full",
            width_pct=100,
            min_height_mm=40,
        )
        page = self.layout(figure, 4)
        equal(page.diagrams, [(15, 15, 195, 55)])
        require(min(row["bounds_mm"][1] for row in page.rows) > FIGURE_BOTTOM)
        page.verify()

    @staticmethod
    def test_full_width_figure_starts_below_a_task_number() -> None:
        """Reserve the full width after the task heading."""
        item = {"width": 35, "height": 12, "baseline": 9}
        page = PageLayout(
            InkCache.model_validate({"items": {"text": {"word": [item]}}}),
            1,
            7,
            15,
            (0.3, 2),
        )
        rows = (
            Row((Part("text", "word"),), number=True),
            Row((Part("text", "word"),)),
        )
        figure = Figure("F", "B", side="full", width_pct=100, height_mm=40)
        page.block(0, Block("B", "setup", rows, figure=figure))
        _, top, _, bottom = page.diagrams[0]
        require(page.rows[0]["bounds_mm"][3] < top)
        require(page.rows[1]["bounds_mm"][1] > bottom)
        page.verify()


if __name__ == "__main__":
    unittest.main()
