"""Check A4 export with synthetic strokes.

Copyright 2026 Scrawler MCP contributors.
"""

import json
import sys
import unittest
from contextlib import redirect_stdout
from importlib.util import find_spec
from io import StringIO
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from tests.checks import equal, require

if find_spec("pymupdf") and find_spec("PIL"):
    import pymupdf as pdf

    from scrawler_mcp.domain.content import Figure
    from scrawler_mcp.domain.document import Block, Document, Page
    from scrawler_mcp.domain.ink import InkCache
    from scrawler_mcp.pdf.extract import extract_pdf
    from scrawler_mcp.render.export import draw, main, verify_exports
    from scrawler_mcp.render.layout import layout


@unittest.skipUnless(
    find_spec("pymupdf") and find_spec("PIL"),
    "requires PDF export dependencies",
)
class ExportTests(unittest.TestCase):
    """Check staged files and exported page geometry."""

    @staticmethod
    def test_pdf_extraction_includes_the_whole_stroke() -> None:
        """Extend each edge by half the width of the pen."""
        with TemporaryDirectory() as directory:
            work = Path(directory)
            path = work / "drawing.pdf"
            with pdf.open() as document:
                page = document.new_page(width=250, height=320)
                page.draw_line((50, 50), (140, 140), width=1)
                page.insert_text((60, 180), "Example")
                document.save(path)
            result = extract_pdf(path, work, ocr="never")
            figure, text = result["pages"][0]["items"]
            equal(figure["kind"], "figure")
            equal(figure["bbox"], [49.5, 49.5, 140.5, 140.5])
            require((work / figure["crop"]).is_file())
            equal(text["text"], "Example")

    @staticmethod
    def test_check_only_writes_report_and_finishes_without_rendering() -> None:
        """Keep check-only runs free of rendered files."""
        with TemporaryDirectory() as directory:
            job = Path(directory)
            work = job / "work"
            work.mkdir()
            source = work / "pages.md"
            source.write_text("word\n", encoding="utf-8")
            cache = {
                "items": {
                    "text": {
                        "word": [{"width": 30, "height": 18, "baseline": 12}]
                    }
                }
            }
            (work / "ink-cache.json").write_text(
                json.dumps(cache), encoding="utf-8"
            )

            stdout = StringIO()
            with (
                patch.object(
                    sys,
                    "argv",
                    [
                        "export.py",
                        str(source),
                        "--check-only",
                        "--check-seeds",
                        "1",
                    ],
                ),
                redirect_stdout(stdout),
            ):
                main()

            report = json.loads(
                (work / "layout-check.json").read_text(encoding="utf-8")
            )
            equal(report["checked_seeds"], [42, 43])
            equal(len(report["pages"]), 1)
            require(
                "1 A4 pages. Geometry checked for seeds [42, 43]."
                in stdout.getvalue()
            )
            require(not (job / "output").exists())
            require(not (work / "render-42").exists())

    @staticmethod
    def test_verify_exports_accepts_a_figure_shorter_than_one_pixel() -> None:
        """Allow a reservation that covers no complete pixel."""
        figure = Figure(
            "F1",
            "B1",
            after="block_start",
            side="full",
            width_pct=100,
            height_mm=0.01,
        )
        block = Block(id="B1", role="figure", figure=figure)
        pages, _ = layout(
            Document(pages=(Page(blocks=(block,)),)),
            InkCache(items={}),
            seed=42,
            margin=6,
        )

        with TemporaryDirectory() as directory:
            stage = Path(directory)
            draw(pages, stage)
            verify_exports(stage, pages)
