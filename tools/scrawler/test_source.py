import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from pdf_markup import Section, markup
from source import Figure, _parse_marked, break_math, parse_file, parse_row


PAGE = "// @page id=01 format=A4\n"
SETUP = "// @block id=B01 role=setup task=28.25.1\n28.25.1\nУсловие.\n// @endblock\n"
LEFT = "a_1 + a_2 + a_3 + a_4 + a_5 + a_6 + a_7 + a_8 + a_9 + a_10 + a_11"
RIGHT = "b_1 + b_2 + b_3"
LONG = LEFT + " {} " + RIGHT  # longer than 68 characters: the row is cut before a top-level "="


class MarkedSourceTests(unittest.TestCase):
    def parse(self, text):
        return _parse_marked(text, "pages.txt")

    def test_decimals_stay_in_calculations(self):
        blocks = self.parse(
            PAGE + SETUP
            + "// @block id=B02 role=calculation task=28.25.1\n1.25\n// @endblock"
        )[0]
        self.assertTrue(blocks[0].rows[0].number)
        row = blocks[1].rows[0]
        self.assertFalse(row.number)
        self.assertEqual((row.parts[0].kind, row.parts[0].text), ("math", "1.25"))

    def test_numeric_value_equal_to_task_still_is_not_a_heading_in_calculation(self):
        row = self.parse(
            PAGE + "// @block id=B01 role=calculation task=1.25\n1.25\n// @endblock"
        )[0][0].rows[0]
        self.assertFalse(row.number)

    def test_short_explicit_task_number(self):
        row = self.parse(PAGE + SETUP.replace("28.25.1", "12"))[0][0].rows[0]
        self.assertTrue(row.number)

    def test_mismatched_task_number_reports_line(self):
        with self.assertRaisesRegex(ValueError, "pages.txt:3:.*does not match"):
            self.parse(PAGE + SETUP.replace("task=28.25.1", "task=28.25.2"))

    def test_figure_after_block_and_reused_ids_are_page_local(self):
        figure = "// @figure id=F01 anchor=B01 after=task_number side=right\n"
        pages = self.parse(PAGE + SETUP + figure + PAGE.replace("01", "02") + figure + SETUP)
        expected = Figure("F01", "B01")
        self.assertEqual([p[0].figure for p in pages], [expected, expected])

    def test_figure_cannot_point_to_other_page(self):
        with self.assertRaisesRegex(ValueError, "pages.txt:2:.*on the same page"):
            self.parse(
                PAGE + "// @figure id=F01 anchor=B02\n" + SETUP
                + PAGE.replace("01", "02") + SETUP.replace("B01", "B02")
            )

    def test_nonfinite_figure_sizes_rejected_at_source(self):
        for invalid in ("height_mm=nan", "height_mm=inf", "min_height_mm=nan"):
            with self.subTest(invalid=invalid):
                with self.assertRaisesRegex(ValueError, "pages.txt:2:"):
                    self.parse(PAGE + f"// @figure id=F01 anchor=B01 {invalid}\n" + SETUP)

    def test_explicit_page_requires_id_and_a4_format(self):
        for header, message in (
            ("// @page format=A4", "needs id"),
            ("// @page id=P1", "needs format=A4"),
            ("// @page id=P1 format=A5", "only format=A4"),
            ("// @page id=P1format=A4", "expected name=value"),
            ("// @page id=P1 format=A4 id=P2", "duplicate option 'id'"),
        ):
            with self.subTest(header=header):
                with self.assertRaisesRegex(ValueError, f"pages.txt:1:.*{message}"):
                    self.parse(header + "\n" + SETUP)

    def test_page_ids_are_unique_within_a_file(self):
        with self.assertRaisesRegex(ValueError, "pages.txt:6:.*duplicate page id '01'"):
            self.parse(PAGE + SETUP + PAGE + SETUP)

    def test_implicit_single_page_still_works(self):
        self.assertEqual(self.parse(SETUP), self.parse(PAGE + SETUP))

    def test_late_page_header_reports_the_error(self):
        with self.assertRaisesRegex(ValueError, "pages.txt:5:.*@page must precede"):
            self.parse(SETUP + PAGE + SETUP)

    def test_unclosed_and_empty_blocks_have_line_numbers(self):
        with self.assertRaisesRegex(ValueError, "pages.txt:2:.*unclosed block 'B01'"):
            self.parse(PAGE + SETUP.removesuffix("// @endblock\n"))
        with self.assertRaisesRegex(ValueError, "pages.txt:3:.*empty block 'B01'"):
            self.parse(PAGE + "// @block id=B01 role=setup\n// @endblock\n")

    def test_unsupported_directives_cannot_touch_arguments(self):
        with self.assertRaisesRegex(ValueError, "pages.txt:4:.*unknown service directive"):
            self.parse(PAGE + SETUP.replace("Условие.", '// @line"Условие."'))

    def test_line_directive_requires_one_nonempty_unicode_line(self):
        for body in ('"text\\u2028"', '"text\\r"', '"\\uD800"', '""', 'true', '"a\\u000bb"', '"a\\u001eb"', '"\\t"'):
            with self.subTest(body=body):
                with self.assertRaisesRegex(ValueError, "pages.txt:4:.*containing one line"):
                    self.parse(PAGE + SETUP.replace("Условие.", "// @line " + body))

    def test_line_directive_rejects_control_characters_and_reads_a_tab_as_a_space(self):
        for body in ('"\\u0007"', '"текст\\u001f"', '"\\u0000"', '"\\u0001"'):
            with self.subTest(body=body):
                with self.assertRaisesRegex(ValueError, "pages.txt:4:.*without control characters"):
                    self.parse(PAGE + SETUP.replace("Условие.", "// @line " + body))
        blocks = self.parse(PAGE + SETUP.replace("Условие.", '// @line "Условие\\tзадачи."'))[0]
        self.assertEqual([(part.kind, part.text) for part in blocks[0].rows[1].parts], [("text", "Условие задачи.")])

    def test_compound_relations_are_not_split_before_their_equals(self):
        """MathJax prints <=, >=, :=, != and == as one sign: a line is not cut between its two characters."""
        for relation in ("<=", ">=", ":=", "!=", "==", "<==", "\\not="):
            with self.subTest(relation=relation):
                self.assertEqual(break_math(LONG.format(relation), "equals"), (LONG.format(relation),))
        self.assertEqual(break_math("x = a <= b", "equals"), ("x", "= a <= b"))
        self.assertEqual(break_math("n! = n", "equals"), ("n!", "= n"))  # a factorial, then a relation of its own
        self.assertEqual(break_math("a <= {b = c}", "equals"), ("a <= {b = c}",))  # depth is checked before the sign

    def test_long_formulas_are_cut_before_ordinary_equals_only(self):
        whole = parse_row("$" + LONG.format("<=") + "$")[0]
        self.assertEqual((whole.kind, whole.text, whole.continuation), ("math", LONG.format("<="), ()))
        cut = parse_row("$" + LONG.format("=") + "$")[0]
        self.assertEqual(cut.continuation, (LEFT, "= " + RIGHT))  # as before: the "=" opens the next line
        tail = "= c_1 + c_2 + c_3 + c_4 + c_5 + c_6 + c_7"
        chain = parse_row("$" + LONG.format("<=") + " " + tail + "$")[0]
        self.assertEqual(chain.continuation, (LONG.format("<="), tail))

    def test_legacy_page_break_cannot_be_mixed_into_a_marked_block(self):
        with self.assertRaisesRegex(ValueError, "pages.txt:4:.*legacy markers"):
            self.parse(PAGE + SETUP.replace("Условие.", "---"))

    def test_pdf_markup_round_trip_keeps_literal_markers_and_full_width_figure(self):
        source = markup(
            1,
            [Section("B01", "calculation", lines=["// @page", "---", "[/aside]"]), Section("B02", "figure")],
            [{"id": "F01", "anchor": "B02", "after": "block_start", "side": "full", "width_pct": 100, "height_mm": 50}],
        )
        text, image = self.parse(source)[0]
        self.assertEqual([" ".join(part.text for part in row.parts) for row in text.rows], ["// @page", "---", "[/aside]"])
        self.assertEqual([row.break_before for row in text.rows], [True, False, False])
        self.assertEqual(image.figure, Figure("F01", "B02", "block_start", "full", 100, 50))

    def test_line_mode_preserves_source_lines_and_separate_equation_tags(self):
        body = "Начало.\n$x=1$\n(1)\n// комментарий\nДальше.\n\nКонец.\n"
        template = PAGE + "// @block id=B01 role=calculation{option}\n" + body + "// @endblock\n"
        flow = self.parse(template.format(option=""))[0][0].rows
        explicit_flow = self.parse(template.format(option=" lines=flow"))[0][0].rows
        preserve = self.parse(template.format(option=" lines=preserve"))[0][0].rows
        self.assertEqual(flow, explicit_flow)
        self.assertEqual([row.break_before for row in flow], [True, False, False, True])
        self.assertEqual([row.break_before for row in preserve], [True] * 5)
        self.assertEqual([part.text for part in flow[1].parts], ["x=1", "(1)"])
        self.assertEqual([(part.kind, part.text) for part in preserve[2].parts], [("math", "(1)")])

    def test_invalid_line_mode_reports_block_line(self):
        with self.assertRaisesRegex(ValueError, "pages.txt:2:.*lines must be flow or preserve"):
            self.parse(PAGE + SETUP.replace("role=setup", "role=setup lines=unknown"))

    def test_inline_empty_formula_reports_the_source_line(self):
        with self.assertRaisesRegex(ValueError, "pages.txt:4:.*Empty LaTeX expression"):
            self.parse(PAGE + SETUP.replace("Условие.", "Условие $ $ в строке."))

    def test_parse_file_keeps_legacy_sources_and_detects_indented_directives(self):
        with TemporaryDirectory() as directory:
            legacy = Path(directory) / "pages.md"
            legacy.write_text("# 28.25.1\nУсловие.\n---\n$1.25$\n", encoding="utf-8-sig")
            self.assertEqual(len(parse_file(legacy)), 2)
            marked = Path(directory) / "page.txt"
            marked.write_text("\u00a0//\u00a0@page id=01 format=A4\n" + SETUP, encoding="utf-8-sig")
            self.assertEqual(parse_file(marked), self.parse(PAGE + SETUP))


if __name__ == "__main__":
    unittest.main()
