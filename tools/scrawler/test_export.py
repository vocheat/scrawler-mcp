import json
import re
import sys
import unittest
from contextlib import redirect_stdout
from importlib.util import find_spec
from io import StringIO
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch


@unittest.skipUnless(find_spec("pymupdf") and find_spec("PIL"), "requires PDF export dependencies")
class ExportTests(unittest.TestCase):
    def prepare(self, job, cache, text="word\n", **extra):
        """A work folder with a legacy source and a strokes cache. -> (work, source)."""
        work = Path(job) / "work"
        work.mkdir()
        source = work / "pages.md"
        source.write_text(text, encoding="utf-8")
        (work / "ink-cache.json").write_text(json.dumps({"items": cache, **extra}), encoding="utf-8")
        return work, source

    def test_check_only_writes_report_and_finishes_without_rendering(self):
        from export import main

        with TemporaryDirectory() as directory:
            job = Path(directory)
            work = job / "work"
            work.mkdir()
            source = work / "pages.md"
            source.write_text("word\n", encoding="utf-8")
            cache = {"items": {"text": {"word": [{"width": 30, "height": 18, "baseline": 12}]}}}
            (work / "ink-cache.json").write_text(json.dumps(cache), encoding="utf-8")

            stdout = StringIO()
            with patch.object(sys, "argv", ["export.py", str(source), "--check-only", "--check-seeds", "1"]):
                with redirect_stdout(stdout):
                    main()

            report = json.loads((work / "layout-check.json").read_text(encoding="utf-8"))
            self.assertEqual(report["checked_seeds"], [42, 43])
            self.assertEqual(len(report["pages"]), 1)
            self.assertIn("1 A4 pages. Geometry checked for seeds [42, 43].", stdout.getvalue())
            self.assertFalse((job / "output").exists())
            self.assertFalse((work / "render-42").exists())

    def test_flagged_fragments_name_their_kind_and_cached_variant(self):
        from export import quality
        from layout import layout
        from source import Block, Part, Row

        item = {"width": 30, "height": 18, "baseline": 12, "risk": {"weak": ["2"]}}
        block = Block("block", (Row((Part("math", "x^2=1."),)),), id="B1", role="setup")
        pages, _ = layout([[block]], {"math": {"x^2=1.": [item]}}, seed=42, margin=6)

        report = quality(pages)
        self.assertEqual(report["summary"], {"weak": 1})
        self.assertEqual({key: report["flagged"][0][key] for key in ("page", "kind", "variant", "text", "notes")},
                         {"page": 1, "kind": "math", "variant": 0, "text": "x^2=1.", "notes": {"weak": ["2"]}})

    def test_verify_exports_accepts_a_figure_shorter_than_one_pixel(self):
        from export import draw, verify_exports
        from layout import layout
        from source import Block, Figure

        figure = Figure("F1", "B1", after="block_start", side="full", width_pct=100, height_mm=0.01)
        block = Block("block", id="B1", role="figure", figure=figure)
        pages, _ = layout([[block]], {}, seed=42, margin=6)

        with TemporaryDirectory() as directory:
            stage = Path(directory)
            draw(pages, stage)
            verify_exports(stage, pages)

    def test_verify_exports_reports_a_daub_in_a_figure_area_as_a_value_error(self):
        from export import draw, verify_exports
        from layout import PAGE_H, PAGE_W, layout
        from source import Block, Figure
        from PIL import Image

        figure = Figure("F1", "B1", after="block_start", side="full", width_pct=100, height_mm=20)
        block = Block("block", id="B1", role="figure", figure=figure)
        pages, _ = layout([[block]], {}, seed=42, margin=6)

        with TemporaryDirectory() as directory:
            stage = Path(directory)
            draw(pages, stage)
            with Image.open(stage / "page1.png") as image:  # a speck inside the blank band
                x, y = round(100 / PAGE_W * image.width), round(16 / PAGE_H * image.height)
                image.putpixel((x, y), (0, 0, 0))
                image.save(stage / "page1.png", dpi=image.info["dpi"])
            with self.assertRaises(ValueError) as caught:
                verify_exports(stage, pages)
            self.assertNotIsInstance(caught.exception, AssertionError)
            self.assertEqual(str(caught.exception), "Figure area on page 1 is not blank")

    def test_verify_exports_names_a_page_image_without_its_resolution(self):
        from export import draw, verify_exports
        from layout import layout
        from source import Block, Figure
        from PIL import Image

        figure = Figure("F1", "B1", after="block_start", side="full", width_pct=100, height_mm=0.01)
        pages, _ = layout([[Block("block", id="B1", role="figure", figure=figure)]], {}, seed=42, margin=6)

        with TemporaryDirectory() as directory:
            stage = Path(directory)
            draw(pages, stage)
            with Image.open(stage / "page1.png") as image:  # saved again without the resolution
                image.save(stage / "page1.png")
            with self.assertRaisesRegex(ValueError, r"page1\.png must be 2480 x 3508 pixels at 300 dpi\."):
                verify_exports(stage, pages)

    def test_review_font_draws_cyrillic_and_not_the_missing_glyph(self):
        from export import find_review_font, review_font
        from PIL import Image, ImageDraw

        if find_review_font() is None:
            self.skipTest("This system has no font with Cyrillic glyphs.")
        font = review_font()

        def raster(char):
            image = Image.new("L", (60, 48), 0)
            ImageDraw.Draw(image).text((2, 2), char, fill=255, font=font)
            return image.tobytes()

        self.assertTrue(any(raster("П")))
        self.assertNotEqual(raster("П"), raster("\uffff"))

    def test_review_font_falls_back_to_the_default_font(self):
        from export import review_font
        from PIL import ImageFont

        default = object()
        missing = patch.object(ImageFont, "truetype", side_effect=OSError("cannot open resource"))
        latin_only = patch.object(ImageFont, "truetype", return_value=ImageFont.load_default(size=26))
        for candidates in (missing, latin_only):  # no system font at all, or none with Cyrillic glyphs
            with self.subTest(candidates=candidates), candidates:
                with patch.object(ImageFont, "load_default", return_value=default):
                    self.assertIs(review_font(), default)

    def test_report_lists_the_symbols_the_classifier_does_not_check(self):
        from export import main

        with TemporaryDirectory() as directory:
            cache = {"text": {"word": [{"width": 30, "height": 18, "baseline": 12}]}}
            work, source = self.prepare(Path(directory), cache, unchecked=["ε", "∫"])
            with patch.object(sys, "argv", ["export.py", str(source), "--check-only"]):
                with redirect_stdout(StringIO()):
                    main()

            report = json.loads((work / "layout-check.json").read_text(encoding="utf-8"))
            self.assertEqual(report["quality"]["unchecked_symbols"], ["ε", "∫"])

    def test_a_fragment_without_cached_strokes_is_named_before_anything_is_written(self):
        from export import main

        with TemporaryDirectory() as directory:
            cache = {"text": {"word": [{"width": 30, "height": 18, "baseline": 12}]}}
            work, source = self.prepare(Path(directory), cache, text="word\nother\n")
            with patch.object(sys, "argv", ["export.py", str(source)]):
                with self.assertRaisesRegex(ValueError, r"no strokes for text 'other'\. Run generate\.py"):
                    main()

            self.assertEqual(sorted(path.name for path in work.iterdir()), ["ink-cache.json", "pages.md"])
            self.assertFalse((Path(directory) / "output").exists())

    def test_failed_export_keeps_the_previous_report_and_sheets(self):
        from export import main

        with TemporaryDirectory() as directory:
            job = Path(directory)
            cache = {"text": {"word": [{"width": 30, "height": 18, "baseline": 12}]}}
            work, source = self.prepare(job, cache)
            previous = json.dumps({"seed": "previous"})
            (work / "layout-report.json").write_text(previous, encoding="utf-8")
            (work / "review-sheet-2.png").write_bytes(b"previous sheet")
            broken = patch("export.draw", side_effect=RuntimeError("disk full"))
            with patch.object(sys, "argv", ["export.py", str(source)]), broken:
                with self.assertRaisesRegex(RuntimeError, "disk full"):
                    main()

            self.assertEqual((work / "layout-report.json").read_text(encoding="utf-8"), previous)
            self.assertEqual((work / "review-sheet-2.png").read_bytes(), b"previous sheet")
            self.assertFalse((job / "output").exists())

    def test_published_export_replaces_the_report_and_the_sheets_of_the_previous_run(self):
        from export import main
        from PIL import Image

        with TemporaryDirectory() as directory:
            job = Path(directory)
            item = {"width": 30, "height": 18, "baseline": 12, "path": "M 1 1 C 2 2 3 3 4 4", "risk": {"weak": ["w"]}}
            work, source = self.prepare(job, {"text": {"word": [item]}})
            (work / "layout-report.json").write_text(json.dumps({"seed": "previous"}), encoding="utf-8")
            (work / "review-sheet-2.png").write_bytes(b"stale sheet")
            with patch.object(sys, "argv", ["export.py", str(source)]), redirect_stdout(StringIO()):
                main()

            self.assertEqual(sorted(path.name for path in work.glob("review-sheet*.png")), ["review-sheet.png"])
            with Image.open(work / "review-sheet.png") as sheet:
                self.assertEqual(sheet.size, (2400, 6000))
            report = json.loads((work / "layout-report.json").read_text(encoding="utf-8"))
            self.assertEqual((report["seed"], report["quality"]["summary"]), (42, {"weak": 1}))
            self.assertEqual(report["quality"]["unchecked_symbols"], [])
            self.assertEqual(sorted(path.name for path in (job / "output").iterdir()),
                             ["page1.pdf", "page1.png", "page1.svg", "pages.pdf"])
            self.assertFalse([path for path in work.iterdir() if path.name.startswith(".")])  # no temporary left

    def test_seed_check_failure_names_the_seed_and_keeps_the_page_of_the_error(self):
        from export import main
        from layout import FitError, layout
        from source import parse_sources

        with TemporaryDirectory() as directory:
            cache = {"text": {"word": [{"width": 30, "height": 18, "baseline": 12}]}}
            work, source = self.prepare(Path(directory), cache)
            placed = layout(parse_sources([source]), cache, 42, 6)
            failure = FitError("Cannot fit the requested A4 pages. Page 2: Reserved figure 'F' does not fit")
            argv = ["export.py", str(source), "--check-only", "--check-seeds", "1"]
            message = "Geometry check failed for seed 43\\. " + re.escape(str(failure))
            with patch.object(sys, "argv", argv), patch("export.layout", side_effect=[placed, failure]):
                with self.assertRaisesRegex(FitError, message):
                    main()
            self.assertFalse((work / "layout-check.json").exists())
