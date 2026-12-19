import subprocess
import sys
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from layout import DIAGRAM_CLEARANCE, FitError, PAGE_W, PageLayout, layout
from source import Block, Figure, Part, Row


class FigureLayoutTests(unittest.TestCase):
    def layout(self, figure, count=1):
        item = {"width": 35, "height": 12, "baseline": 9}
        page = PageLayout({"text": {"word": [item]}}, 1, 7, 15, 0.3, 2)
        rows = tuple(Row((Part("text", "word"),), break_before=True) for _ in range(count))
        page.block(0, Block("block", rows[:1], figure=figure))
        if count > 1:
            page.block(1, Block("block", rows[1:]))
        return page

    def test_fixed_figure_does_not_push_next_block_below_it(self):
        figure = Figure("F", "B", after="block_start", height_mm=45)
        page = self.layout(figure, 18)
        x0, y0, x1, y1 = page.diagrams[0]
        next_rows = [row for row in page.rows if row["block"] == 1]
        self.assertLess(next_rows[0]["bounds_mm"][1], y1)
        self.assertGreater(next_rows[-1]["bounds_mm"][1], y1)
        for row in next_rows:
            left, top, right, bottom = row["bounds_mm"]
            if top < y1 and bottom > y0:
                self.assertLessEqual(right, x0 - DIAGRAM_CLEARANCE + 0.001)
        page.verify()

    def test_short_text_geometry_is_unchanged_by_figure(self):
        figure = Figure("F", "B", after="block_start", height_mm=45)
        plain = self.layout(None, 18)
        with_figure = self.layout(figure, 18)
        self.assertEqual(plain.rows, with_figure.rows)
        self.assertEqual(plain.bottom, with_figure.bottom)

    def test_auto_minimum_height_does_not_add_paragraph_spacing(self):
        figure = Figure("F", "B", after="block_start", min_height_mm=40)
        with_figure = self.layout(figure, 4)
        self.assertEqual(self.layout(None, 4).rows, with_figure.rows)
        _, top, _, bottom = with_figure.diagrams[0]
        self.assertAlmostEqual(bottom - top, 40)
        self.assertLess(with_figure.bottom, bottom)
        with_figure.verify()

    def test_row_recovers_its_indent_and_contents_below_the_figure(self):
        cache = {"text": {
            "setup": [{"width": 45, "height": 30, "baseline": 20}],
            "word": [{"width": 35, "height": 12, "baseline": 6}],
            "phrase": [{"width": 80, "height": 12, "baseline": 6}],
        }}
        setup = Row((Part("text", "setup"),))
        first = Row((Part("text", "word"),), break_before=True)
        for width_pct, words in ((33, ("word",)), (60, ("phrase",) * 4)):
            with self.subTest(width_pct=width_pct):
                page = PageLayout(cache, 1, 0, 15, 0.3, 2)
                figure = Figure("F", "B", after="block_start", side="left", width_pct=width_pct, height_mm=16)
                next_row = Row(tuple(Part("text", word) for word in words), break_before=True)
                page.block(0, Block("block", (setup,), figure=figure))
                page.block(1, Block("block", (first, next_row)))

                _, _, figure_right, figure_bottom = page.diagrams[0]
                first_left, first_top, _, _ = page.rows[1]["bounds_mm"]
                next_left, next_top, _, _ = page.rows[2]["bounds_mm"]
                self.assertGreaterEqual(first_left, figure_right + DIAGRAM_CLEARANCE)
                self.assertLess(first_top, figure_bottom)
                self.assertLess(next_left, figure_right)
                self.assertAlmostEqual(next_top, figure_bottom)
                self.assertEqual([row["text"] for row in page.rows], ["setup", "word", " ".join(words)])
                page.verify()

    def test_side_area_starts_below_an_earlier_area_it_would_meet(self):
        row = Row((Part("text", "word"),))
        first = Figure("first", "A", after="block_start", side="left", height_mm=40)
        for second in (
            Figure("second", "B", after="block_start", side="left", height_mm=40),
            Figure("second", "B", after="block_start", side="left", width_pct=60, height_mm=40),
            Figure("second", "B", after="block_start", side="right", width_pct=80, height_mm=40),
        ):
            with self.subTest(figure=second):
                page = self.layout(first)
                page.block(1, Block("block", (row,), figure=second))
                self.assertGreaterEqual(page.figures["second"][1], page.figures["first"][3])
                page.verify()

    def test_two_blocks_with_figures_on_one_side_stack_their_areas(self):
        item = {"width": 35, "height": 12, "baseline": 9}
        page = PageLayout({"text": {"word": [item]}}, 1, 7, 15, 0.3, 2)
        rows = (Row((Part("text", "word"),), break_before=True),) * 2
        first = Figure("F1", "A", after="block_start", min_height_mm=40)
        second = Figure("F2", "B", after="block_start", min_height_mm=20)
        page.block(0, Block("block", rows, figure=first))
        page.block(1, Block("block", rows, figure=second))

        self.assertEqual([row["text"] for row in page.rows], ["word"] * 4)
        first_box, second_box = page.diagrams
        self.assertEqual(second_box[:2], (first_box[0], first_box[3]))
        page.verify()

    def test_overlapping_figures_report_both_ids(self):
        first = Figure("first", "A", after="block_start", side="left", height_mm=40)
        page = self.layout(first)
        second = Figure("second", "B", after="block_start", side="left", height_mm=40)
        x0, x1 = page.figure_geometry(second)
        # open_figure() lowers a side area below the areas it would meet; one that still meets
        # an earlier area is refused with both ids.
        with self.assertRaisesRegex(FitError, "'first' and 'second' overlap"):
            page.check_figure(second, (x0, 20, x1, 60))

    def test_disjoint_figures_on_opposite_sides_can_share_a_vertical_band(self):
        row = Row((Part("text", "word"),))
        first = Figure("first", "A", after="block_start", side="left", height_mm=40)
        second = Figure("second", "B", after="block_start", side="right", height_mm=40)
        page = self.layout(first)
        page.block(1, Block("block", (row,), figure=second))

        first_box, second_box = page.diagrams
        self.assertLess(second_box[1], first_box[3])
        self.assertLess(first_box[2], second_box[0])
        page.verify()

    def test_auto_figure_with_zero_minimum_and_no_body_has_no_empty_rectangle(self):
        item = {"width": 35, "height": 12, "baseline": 9}
        page = PageLayout({"text": {"word": [item]}}, 1, 7, 15, 0.3, 2)
        heading = Row((Part("text", "word"),), number=True)
        figure = Figure("F", "B", min_height_mm=0)
        page.block(0, Block("block", (heading,), figure=figure))
        self.assertEqual(page.diagrams, [])
        page.verify()

    def test_long_rows_wrap_alongside_and_use_full_width_below(self):
        item = {"width": 128, "height": 12, "baseline": 9}
        row = Row(tuple(Part("text", str(i)) for i in range(4)), break_before=True)
        cache = {"text": {str(i): [item] for i in range(4)}}
        for side in ("left", "right"):
            with self.subTest(side=side):
                page = PageLayout(cache, 1, 7, 15, 0.3, 2)
                figure = Figure("F", "B", after="block_start", side=side, height_mm=27)
                page.block(0, Block("block", (row,), figure=figure))
                page.block(1, Block("block", (row,) * 6))
                page.verify()
                left, top, right, bottom = page.diagrams[0]
                alongside = [r for r in page.rows if r["bounds_mm"][1] < bottom and r["bounds_mm"][3] > top]
                below = [r for r in page.rows if r["bounds_mm"][1] >= bottom]
                self.assertTrue(any(r["block"] == 1 for r in alongside))
                self.assertTrue(all(len(r["text"].split()) < 4 for r in alongside))
                self.assertTrue(any(r["text"] == "0 1 2 3" for r in below))
                if side == "right":
                    self.assertTrue(any(r["bounds_mm"][2] > left for r in below))
                else:
                    self.assertTrue(any(r["bounds_mm"][0] < right for r in below))
                self.assertEqual(" ".join(r["text"] for r in page.rows).split(), list("0123") * 7)

    def test_formula_continuation_can_wrap_beside_figure(self):
        item = {"height": 12, "baseline": 9}
        cache = {"math": {
            "a=b": [{**item, "width": 480}],
            "a": [{**item, "width": 300}],
            "=b": [{**item, "width": 325}],
        }}
        page = PageLayout(cache, 1, 7, 15, 0.3, 2)
        figure = Figure("F", "B", after="block_start", height_mm=40)
        row = Row((Part("math", "a=b", continuation=("a", "=b")),))
        page.block(0, Block("block", (row,), figure=figure))
        self.assertEqual([r["text"] for r in page.rows], ["a", "=b"])
        self.assertLess(page.bottom, page.diagrams[0][3])
        page.verify()

    def wide_rows(self):
        # The phrase is wider than the third of the page left beside a 70 % figure, but fits the page.
        item = {"width": 35, "height": 12, "baseline": 9}
        cache = {"text": {"word": [item], "phrase": [{**item, "width": 400}]}}
        rows = (Row((Part("text", "word"),), break_before=True), Row((Part("text", "phrase"),), break_before=True))
        return cache, rows

    def test_row_too_wide_beside_a_fixed_figure_goes_below_it(self):
        cache, rows = self.wide_rows()
        figure = Figure("F", "B", after="block_start", side="right", width_pct=70, height_mm=16)

        (page,), size = layout([[Block("block", rows, figure=figure)]], cache, seed=7, margin=15)

        self.assertEqual(size, 1.0)  # the document is not shrunk for want of room beside the figure
        first, phrase = page.rows
        self.assertEqual((first["text"], phrase["text"]), ("word", "phrase"))
        self.assertLess(first["bounds_mm"][3], page.diagrams[0][3])  # beside the figure
        self.assertGreaterEqual(phrase["bounds_mm"][1], page.diagrams[0][3])  # under its lower edge, ...
        self.assertGreater(phrase["bounds_mm"][2], page.diagrams[0][0] - DIAGRAM_CLEARANCE)  # ... at the full width
        page.verify()

    def test_row_too_wide_beside_a_growing_figure_is_still_refused(self):
        cache, rows = self.wide_rows()
        page = PageLayout(cache, 1, 0, 15, 0.3, 2)
        figure = Figure("F", "B", after="block_start", side="right", width_pct=70, min_height_mm=16)
        with self.assertRaisesRegex(FitError, "Too wide alongside figure: phrase"):
            page.block(0, Block("block", rows, figure=figure))

    def test_row_too_wide_beside_a_finished_automatic_figure_goes_below_it(self):
        cache, rows = self.wide_rows()
        page = PageLayout(cache, 1, 0, 15, 0.3, 2)
        figure = Figure("F", "B", after="block_start", side="right", width_pct=70, min_height_mm=16)
        page.block(0, Block("block", (rows[0],), figure=figure))
        page.block(1, Block("block", (rows[1],)))

        phrase = page.rows[1]
        self.assertGreaterEqual(phrase["bounds_mm"][1], page.diagrams[0][3])
        self.assertGreater(phrase["bounds_mm"][2], page.diagrams[0][0] - DIAGRAM_CLEARANCE)
        page.verify()

    def test_row_too_wide_beside_a_legacy_diagram_goes_below_it(self):
        cache, rows = self.wide_rows()
        page = PageLayout(cache, 1, 0, 15, 0.3, 2)
        page.block(0, Block("diagram_start", height=16))
        page.block(1, Block("body", (rows[0], rows[1], rows[0])))

        diagram = page.diagrams[0]
        first, phrase, last = page.rows
        self.assertLessEqual(first["bounds_mm"][2], diagram[0] - DIAGRAM_CLEARANCE)  # within the band beside it
        self.assertGreaterEqual(phrase["bounds_mm"][1], diagram[3] + DIAGRAM_CLEARANCE)
        self.assertGreater(phrase["bounds_mm"][2], diagram[0])
        self.assertGreaterEqual(last["bounds_mm"][1], diagram[3] + DIAGRAM_CLEARANCE)  # the block goes on below
        self.assertEqual(page.right, PAGE_W - 15)  # ... at the full width
        page.block(2, Block("diagram_end"))
        page.verify()

    def test_a_row_that_fits_nowhere_leaves_the_random_state_as_it_was(self):
        cache, rows = self.wide_rows()
        page = PageLayout(cache, 1, 0, 15, 0.3, 2)
        figure = Figure("F", "B", after="block_start", side="right", width_pct=70, min_height_mm=16)
        page.block(0, Block("block", (rows[0],), figure=figure))
        state = page.rng.getstate()

        placed = page.row([page.ink_for("text", "phrase")], [0.0], 1, 1, 0.0, 0.0, page.bottom, None, page.bottom)

        self.assertIsNone(placed)  # too wide beside the growing figure, and below it nothing is known yet
        self.assertEqual(page.rng.getstate(), state)

    def test_full_width_figure_puts_its_caption_below_the_white_band(self):
        figure = Figure("F", "B", after="block_start", side="full", width_pct=100, min_height_mm=40)
        page = self.layout(figure, 4)
        self.assertEqual(page.diagrams, [(15, 15, 195, 55)])
        self.assertGreater(min(row["bounds_mm"][1] for row in page.rows), 55)
        page.verify()

    def test_full_width_figure_starts_below_a_task_number(self):
        item = {"width": 35, "height": 12, "baseline": 9}
        page = PageLayout({"text": {"word": [item]}}, 1, 7, 15, 0.3, 2)
        rows = (Row((Part("text", "word"),), number=True), Row((Part("text", "word"),)))
        figure = Figure("F", "B", side="full", width_pct=100, height_mm=40)
        page.block(0, Block("block", rows, figure=figure))
        _, top, _, bottom = page.diagrams[0]
        self.assertLess(page.rows[0]["bounds_mm"][3], top)
        self.assertGreater(page.rows[1]["bounds_mm"][1], bottom)
        page.verify()


class FragmentRecordTests(unittest.TestCase):
    def test_each_drawn_fragment_reports_its_kind_text_variant_and_box(self):
        item = {"width": 35, "height": 12, "baseline": 9}
        cache = {"text": {"word": [item, {**item, "width": 40}]}, "math": {"a+b": [item]}}
        page = PageLayout(cache, 1, 7, 15, 0.3, 2)
        rows = (Row((Part("text", "word"), Part("math", "a+b"))),
                Row((Part("text", "word"),), break_before=True), Row((Part("text", "word"),), break_before=True))
        page.block(0, Block("block", rows))

        pieces = [piece for row in page.rows for piece in row["pieces"]]
        self.assertEqual([(piece["kind"], piece["text"], piece["variant"]) for piece in pieces],
                         [("text", "word", 0), ("math", "a+b", 0), ("text", "word", 1), ("text", "word", 0)])
        self.assertEqual([len(row["pieces"]) for row in page.rows], [2, 1, 1])
        for row in page.rows[1:]:  # the box of a fragment is the bounds of its strokes
            self.assertEqual(row["pieces"][0]["box_mm"], [round(value, 2) for value in row["bounds_mm"]])


class LayoutErrorTests(unittest.TestCase):
    def test_an_unfittable_page_is_named_in_the_error(self):
        item = {"width": 35, "height": 12, "baseline": 9}
        cache = {"text": {"word": [item]}}
        rows = tuple(Row((Part("text", "word"),), break_before=True) for _ in range(100))
        pages = [[Block("block", rows[:4])], [Block("block", rows)]]
        with self.assertRaisesRegex(FitError, r"Cannot fit the requested A4 pages\. Page 2: "):
            layout(pages, cache, seed=7, margin=15)


class VerifyTests(unittest.TestCase):
    word = {"width": 35, "height": 12, "baseline": 9}

    def page(self, *blocks):
        page = PageLayout({"text": {"word": [self.word]}}, 1, 7, 15, 0.3, 2)
        for index, block in enumerate(blocks):
            page.block(index, block)
        return page

    def test_an_intact_page_passes(self):
        figure = Figure("F", "B", after="block_start", height_mm=40)
        self.page(Block("block", (Row((Part("text", "word"),)),), figure=figure)).verify()

    def test_a_broken_invariant_is_a_value_error_and_not_a_fit_error(self):
        page = self.page(Block("block", (Row((Part("text", "word"),)),)))
        page.ink.append(SimpleNamespace(box=(0, 0, 1, 1), ink=SimpleNamespace(text="x")))
        with self.assertRaises(ValueError) as caught:
            page.verify()
        self.assertNotIsInstance(caught.exception, FitError)
        self.assertIn("leaves the page margin", str(caught.exception))

    def test_ink_in_a_figure_area_is_reported(self):
        figure = Figure("F", "B", after="block_start", side="left", height_mm=40)
        page = self.page(Block("block", (Row((Part("text", "word"),)),), figure=figure))
        page.ink[0] = replace(page.ink[0], box=(16, 16, 30, 30))
        with self.assertRaisesRegex(ValueError, "^ink enters reserved figure area$"):
            page.verify()

    def test_a_figure_area_outside_the_margins_is_reported(self):
        page = self.page(Block("block", (Row((Part("text", "word"),)),)))
        page.figures["F"] = (15, 100, PAGE_W, 120)
        with self.assertRaisesRegex(ValueError, "reserved figure area leaves the page margin"):
            page.verify()

    def test_overlapping_rows_are_reported(self):
        page = self.page(Block("block", (Row((Part("text", "word"),)),)))
        page.rows.append(dict(page.rows[0]))
        with self.assertRaisesRegex(ValueError, "Rows overlap: 'word' and 'word'"):
            page.verify()

    def test_layout_does_not_retry_a_page_that_breaks_an_invariant(self):
        block = Block("block", (Row((Part("text", "word"),)),))
        with patch.object(PageLayout, "verify", side_effect=ValueError("ink enters reserved figure area")) as check:
            with self.assertRaisesRegex(ValueError, "ink enters reserved figure area"):
                layout([[block]], {"text": {"word": [self.word]}}, seed=7, margin=15)
        self.assertEqual(check.call_count, 1)  # not once more at a smaller scale

    def test_the_checks_survive_python_optimize(self):
        code = (
            "from types import SimpleNamespace\n"
            "from layout import PageLayout\n"
            "page = PageLayout({}, 1, 7, 15, 0.3, 2)\n"
            "page.ink.append(SimpleNamespace(box=(0, 0, 1, 1), ink=SimpleNamespace(text='x')))\n"
            "try:\n"
            "    page.verify()\n"
            "except ValueError as error:\n"
            "    print(error)\n"
            "else:\n"
            "    raise SystemExit('ink outside the margins was accepted')\n"
        )
        result = subprocess.run([sys.executable, "-X", "utf8", "-B", "-O", "-c", code], cwd=Path(__file__).parent,
                                capture_output=True, text=True, encoding="utf-8")
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("leaves the page margin", result.stdout)


if __name__ == "__main__":
    unittest.main()