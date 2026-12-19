"""Exercise the two supported worksheet formats.

Copyright 2026 Scrawler MCP contributors.
"""

import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from scrawler_mcp.domain.content import Figure
from scrawler_mcp.domain.document import Block
from scrawler_mcp.pdf.markup import Section, markup
from scrawler_mcp.source import parse_file, parse_marked
from tests.checks import equal, raises, require

PAGE = "// @page id=01 format=A4\n"
SETUP = """// @block id=B01 role=setup task=28.25.1
28.25.1
Условие.
// @endblock
"""


class MarkedSourceTests(unittest.TestCase):
    """Parse marked worksheets and check source diagnostics."""

    @staticmethod
    def _parse(text: str) -> list[tuple[Block, ...]]:
        return [page.blocks for page in parse_marked(text, "pages.txt").pages]

    def test_decimals_stay_in_calculations(self) -> None:
        """Keep decimal values in calculation blocks."""
        blocks = self._parse(
            PAGE
            + SETUP
            + (
                "// @block id=B02 role=calculation task=28.25.1\n1.25\n// "
                "@endblock"
            )
        )[0]
        require(blocks[0].rows[0].number)
        row = blocks[1].rows[0]
        require(not row.number)
        equal((row.parts[0].kind, row.parts[0].text), ("math", "1.25"))

    def test_numeric_value_equal_to_task_still_is_not_a_heading_in_calculation(
        self,
    ) -> None:
        """Distinguish a numeric result from a task heading."""
        row = self._parse(
            PAGE
            + "// @block id=B01 role=calculation task=1.25\n1.25\n// @endblock"
        )[0][0].rows[0]
        require(not row.number)

    def test_short_explicit_task_number(self) -> None:
        """Recognize an explicitly declared short task number."""
        row = self._parse(PAGE + SETUP.replace("28.25.1", "12"))[0][0].rows[0]
        require(row.number)

    def test_mismatched_task_number_reports_line(self) -> None:
        """Locate a heading that disagrees with its task attribute."""
        with raises(ValueError, "pages.txt:3:.*does not match"):
            self._parse(PAGE + SETUP.replace("task=28.25.1", "task=28.25.2"))

    def test_figure_after_block_and_reused_ids_are_page_local(self) -> None:
        """Resolve late figures within their own page."""
        figure = "// @figure id=F01 anchor=B01 after=task_number side=right\n"
        pages = self._parse(
            PAGE + SETUP + figure + PAGE.replace("01", "02") + figure + SETUP
        )
        expected = Figure("F01", "B01")
        equal([p[0].figure for p in pages], [expected, expected])

    def test_figure_cannot_point_to_other_page(self) -> None:
        """Reject a figure whose anchor is on a different page."""
        with raises(ValueError, "pages.txt:2:.*on the same page"):
            self._parse(
                PAGE
                + "// @figure id=F01 anchor=B02\n"
                + SETUP
                + PAGE.replace("01", "02")
                + SETUP.replace("B01", "B02")
            )

    def test_nonfinite_figure_sizes_rejected_at_source(self) -> None:
        """Reject nonfinite dimensions at the figure declaration."""
        for invalid in ("height_mm=nan", "height_mm=inf", "min_height_mm=nan"):
            with (
                self.subTest(invalid=invalid),
                raises(ValueError, "pages.txt:2:"),
            ):
                self._parse(
                    PAGE + f"// @figure id=F01 anchor=B01 {invalid}\n" + SETUP
                )

    def test_explicit_page_requires_id_and_a4_format(self) -> None:
        """Check required page attributes and reject duplicates."""
        for header, message in (
            ("// @page format=A4", "needs id"),
            ("// @page id=P1", "needs format=A4"),
            ("// @page id=P1 format=A5", "only format=A4"),
            ("// @page id=P1format=A4", "expected name=value"),
            ("// @page id=P1 format=A4 id=P2", "duplicate option 'id'"),
        ):
            with (
                self.subTest(header=header),
                raises(ValueError, f"pages.txt:1:.*{message}"),
            ):
                self._parse(header + "\n" + SETUP)

    def test_page_ids_are_unique_within_a_file(self) -> None:
        """Reject repeated page identifiers in one source."""
        with raises(ValueError, "pages.txt:6:.*duplicate page id '01'"):
            self._parse(PAGE + SETUP + PAGE + SETUP)

    def test_implicit_single_page_still_works(self) -> None:
        """Allow an implicit page in standalone input."""
        equal(self._parse(SETUP), self._parse(PAGE + SETUP))

    def test_late_page_header_reports_the_error(self) -> None:
        """Locate a page header following an implicit block."""
        with raises(ValueError, "pages.txt:5:.*@page must precede"):
            self._parse(SETUP + PAGE + SETUP)

    def test_unclosed_and_empty_blocks_have_line_numbers(self) -> None:
        """Identify the start of an unfinished or empty block."""
        with raises(ValueError, "pages.txt:2:.*unclosed block 'B01'"):
            self._parse(PAGE + SETUP.removesuffix("// @endblock\n"))
        with raises(ValueError, "pages.txt:3:.*empty block 'B01'"):
            self._parse(PAGE + "// @block id=B01 role=setup\n// @endblock\n")

    def test_unsupported_directives_cannot_touch_arguments(self) -> None:
        """Reject unknown directives with attached arguments."""
        with raises(ValueError, "pages.txt:4:.*unknown service directive"):
            self._parse(PAGE + SETUP.replace("Условие.", '// @line"Условие."'))

    def test_line_directive_requires_one_nonempty_unicode_line(self) -> None:
        """Require one nonempty Unicode string per literal line."""
        for body in ('"text\\u2028"', '"text\\r"', '"\\uD800"', '""', "true"):
            with (
                self.subTest(body=body),
                raises(ValueError, "pages.txt:4:.*containing one line"),
            ):
                self._parse(
                    PAGE + SETUP.replace("Условие.", "// @line " + body)
                )

    def test_legacy_page_break_cannot_be_mixed_into_a_marked_block(
        self,
    ) -> None:
        """Reject legacy page breaks inside marked blocks."""
        with raises(ValueError, "pages.txt:4:.*legacy markers"):
            self._parse(PAGE + SETUP.replace("Условие.", "---"))

    def test_pdf_markup_round_trip_keeps_literal_markers_and_full_width_figure(
        self,
    ) -> None:
        """Round-trip a full-width figure and literal directives."""
        source = markup(
            1,
            [
                Section(
                    "B01", "calculation", lines=["// @page", "---", "[/aside]"]
                ),
                Section("B02", "figure"),
            ],
            [
                {
                    "id": "F01",
                    "anchor": "B02",
                    "after": "block_start",
                    "side": "full",
                    "width_pct": 100,
                    "height_mm": 50,
                }
            ],
        )
        text, image = self._parse(source)[0]
        equal(
            [" ".join(part.text for part in row.parts) for row in text.rows],
            ["// @page", "---", "[/aside]"],
        )
        equal([row.break_before for row in text.rows], [True, False, False])
        equal(
            image.figure, Figure("F01", "B02", "block_start", "full", 100, 50)
        )

    def test_line_mode_preserves_source_lines_and_separate_equation_tags(
        self,
    ) -> None:
        """Keep equation tags separate when preserving lines."""
        body = """Начало.
$x=1$
(1)
// комментарий
Дальше.

Конец.
"""
        template = (
            PAGE
            + "// @block id=B01 role=calculation{option}\n"
            + body
            + "// @endblock\n"
        )
        flow = self._parse(template.format(option=""))[0][0].rows
        explicit_flow = self._parse(template.format(option=" lines=flow"))[0][
            0
        ].rows
        preserve = self._parse(template.format(option=" lines=preserve"))[0][
            0
        ].rows
        equal(flow, explicit_flow)
        equal([row.break_before for row in flow], [True, False, False, True])
        equal([row.break_before for row in preserve], [True] * 5)
        equal([part.text for part in flow[1].parts], ["x=1", "(1)"])
        equal(
            [(part.kind, part.text) for part in preserve[2].parts],
            [("math", "(1)")],
        )

    def test_invalid_line_mode_reports_block_line(self) -> None:
        """Report a bad line mode at its block declaration."""
        with raises(
            ValueError, "pages.txt:2:.*lines must be flow or preserve"
        ):
            self._parse(
                PAGE + SETUP.replace("role=setup", "role=setup lines=unknown")
            )

    def test_inline_empty_formula_reports_the_source_line(self) -> None:
        """Locate empty inline math at its original source line."""
        with raises(ValueError, "pages.txt:4:.*Empty LaTeX expression"):
            self._parse(
                PAGE + SETUP.replace("Условие.", "Условие $ $ в строке.")
            )

    @staticmethod
    def test_legacy_files_and_indented_directives() -> None:
        """Detect legacy files and indented service directives."""
        with TemporaryDirectory() as directory:
            legacy = Path(directory) / "pages.md"
            legacy.write_text(
                """# 28.25.1
Условие.
---
$1.25$
""",
                encoding="utf-8-sig",
            )
            equal(len(parse_file(legacy).pages), 2)
            marked = Path(directory) / "page.txt"
            marked.write_text(
                "\u00a0//\u00a0@page id=01 format=A4\n" + SETUP,
                encoding="utf-8-sig",
            )
            equal(parse_file(marked), parse_marked(PAGE + SETUP, marked))


if __name__ == "__main__":
    unittest.main()
