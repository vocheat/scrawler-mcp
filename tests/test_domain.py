"""Exercise validated content, page assembly and pagination.

Copyright 2026 Scrawler MCP contributors.
"""

import unittest
from dataclasses import FrozenInstanceError, fields, replace
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import override

from pydantic import TypeAdapter, ValidationError
from pydantic_core import ArgsKwargs

from scrawler_mcp.domain.content import Figure, Part, Row
from scrawler_mcp.domain.document import (
    Block,
    DiagramEnd,
    DiagramStart,
    Document,
    LegacyPage,
    LegacyText,
    Page,
)
from scrawler_mcp.domain.ink import InkCache
from scrawler_mcp.domain.layout import LayoutScale
from scrawler_mcp.pdf.markup import Section, markup
from scrawler_mcp.render.paginate import paginate
from scrawler_mcp.source import parse_marked_page, parse_sources
from tests.checks import equal, raises, require


class ContentTests(unittest.TestCase):
    """Validate individual values without the text parser."""

    def test_fragment_kind_content_and_spacing(self) -> None:
        """Validate the content and spacing of each fragment kind."""
        for args in (
            ("latex", "x"),
            ("math", "  "),
            ("text", ""),
            ("text", "a", float("inf")),
            ("text", "a", -1),
            ("text", "a", "1"),
            ("text", "a", 1, ("b", "c")),
        ):
            with self.subTest(args=args), raises(ValidationError):
                TypeAdapter(Part).validate_python(ArgsKwargs(args))

    def test_rows_are_nonempty_and_immutable(self) -> None:
        """Reject empty rows and attempts to edit a row."""
        with raises(ValidationError):
            Row(())
        row = Row((Part("text", "ABC"),))
        for field in fields(row.parts[0]):
            with self.subTest(field=field.name), raises(FrozenInstanceError):
                setattr(row.parts[0], field.name, "CD")
        with raises(ValidationError):
            replace(row, parts=())

    def test_figure_geometry_is_validated_without_the_parser(self) -> None:
        """Validate figure dimensions without parsing a file."""
        equal(Figure("F", "B", side="full").width_pct, 100)
        equal(Figure("F", "B", min_height_mm=0).width_pct, 33)
        for kwargs in (
            {"side": "full", "width_pct": 33},
            {"side": "full", "min_height_mm": 0},
            {"side": "center"},
            {"after": "text"},
            {"width_pct": 81},
            {"width_pct": 4},
            {"min_height_mm": -1},
            {"height_mm": 0},
            {"height_mm": float("nan")},
        ):
            with (
                self.subTest(options=kwargs),
                raises(ValidationError),
            ):
                TypeAdapter(Figure).validate_python(
                    ArgsKwargs(("F", "B"), kwargs)
                )

    def test_fixed_scale_is_a_pair_of_bounded_numbers(self) -> None:
        """Check both scale factors and their limits."""
        for args in (
            (1.0,),
            (0.75, 1),
            (1, 0.65),
            (float("nan"), 1),
            (1, 1.01),
        ):
            with self.subTest(args=args), raises(ValidationError):
                TypeAdapter(LayoutScale).validate_python(ArgsKwargs(args))


class DocumentTests(unittest.TestCase):
    """Check whole-page constraints and conversion round trips."""

    @override
    def setUp(self) -> None:
        self.row = Row((Part("text", "Условие"),))
        self.block = Block("B", "setup", (self.row,))

    def test_incomplete_or_inconsistent_blocks_are_rejected(self) -> None:
        """Reject missing and conflicting block attributes."""
        for kwargs in (
            {"rows": ()},
            {"role": "unknown"},
            {"role": "figure"},
            {"figure": Figure("F", "other", after="block_start")},
            {"figure": Figure("F", "B")},
            {"rows": (self.row, replace(self.row, number=True))},
        ):
            with (
                self.subTest(options=kwargs),
                raises(ValidationError),
            ):
                replace(self.block, **kwargs)

    def test_ids_are_unique_on_one_page_only(self) -> None:
        """Allow repeated identifiers only across pages."""
        figure = Figure("F", "B", after="block_start")
        block = replace(self.block, figure=figure)
        other = replace(block, id="C", figure=replace(figure, anchor="C"))
        with raises(ValidationError, "duplicate block"):
            Page(blocks=(block, block))
        with raises(ValidationError, "duplicate figure"):
            Page(blocks=(block, other))
        doc = Document(
            pages=(
                Page(id="01", blocks=(block,)),
                Page(id="02", blocks=(block,)),
            )
        )
        equal(Document.model_validate_json(doc.model_dump_json()), doc)

    def test_documents_and_pages_cannot_be_empty_or_mix_syntax(self) -> None:
        """Require nonempty pages with consistent syntax."""
        with raises(ValidationError):
            Document(pages=())
        with raises(ValidationError):
            Page(blocks=())
        with raises(ValidationError):
            Page.model_validate({
                "blocks": (self.block, LegacyText("body", (self.row,)))
            })
        with raises(ValidationError):
            Page.model_validate({"blocks": (self.block,), "format": "A3"})

    def test_legacy_diagram_markers_must_balance(self) -> None:
        """Reject unmatched legacy diagram markers."""
        start, end = DiagramStart(20), DiagramEnd()
        for blocks in ((start,), (end,), (start, start, end, end)):
            with (
                self.subTest(blocks=blocks),
                raises(ValidationError),
            ):
                LegacyPage(blocks=blocks)
        legacy = LegacyPage(
            blocks=(start, LegacyText("body", (self.row,)), end)
        )
        equal(list(Document(pages=(legacy,)).parts()), list(self.row.parts))

    def test_ink_order_and_variant_counts_include_alternative_formula_breaks(
        self,
    ) -> None:
        """Include alternative line breaks in ink requests."""
        row = Row((
            Part("math", "a=b", continuation=("a", "=b")),
            Part("text", "a"),
            Part("math", "a"),
        ))
        block = replace(self.block, rows=(row, row) + (self.row,) * 5)
        doc = Document(pages=(Page(blocks=(block,)),))
        equal(
            list(doc.ink_requests().items()),
            [
                (("math", "a=b"), 2),
                (("math", "a"), 2),
                (("math", "=b"), 1),
                (("text", "a"), 2),
                (("text", "Условие"), 4),
            ],
        )

    @staticmethod
    def test_pdf_plan_matches_reparsed_published_pages() -> None:
        """Reparse published pages and compare the PDF plan."""
        sections = [
            Section(f"B{i}", "calculation", lines=["word"]) for i in range(2)
        ]
        source = parse_marked_page(markup(1, sections, []), "draft")
        cache = InkCache.model_validate({
            "items": {
                "text": {"word": [{"width": 30, "height": 18, "baseline": 12}]}
            }
        })
        plan = paginate(source.blocks, cache, 42, 6, page_count=2)
        with TemporaryDirectory() as work:
            for number, section in enumerate(sections, 1):
                Path(work, f"page_{number:02}.txt").write_text(
                    markup(number, [section], []), encoding="utf-8"
                )
            equal(parse_sources(work), plan.document)

    def test_invalid_figure_reports_its_declaration_without_validation_trace(
        self,
    ) -> None:
        """Locate a bad figure without exposing a traceback."""
        for option in (
            "side=full width_pct=33",
            "width_pct=nan",
            "after=unknown",
            "after=task_number",
        ):
            source = f"""// @page id=P format=A4
// @figure id=F anchor=B {option}
// @block id=B role=setup
Условие
// @endblock"""
            with (
                self.subTest(option=option),
                raises(ValueError, "^page.txt:2: ") as caught,
            ):
                parse_marked_page(source, "page.txt")
            require("validation error" not in str(caught.exception))
