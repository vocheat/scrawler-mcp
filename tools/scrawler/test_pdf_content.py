"""Unit tests of the normalization of extracted PDF text and of the review draft.

No PDF is opened: a crop, which needs the export environment, is replaced by a recorded path.
"""
import json
from pathlib import Path
import re
from tempfile import TemporaryDirectory
import time
import unittest
from unittest.mock import patch

import pdf_content
from pdf_content import INLINE_MATH, _normalize, _reference, prepare_content


# INLINE_MATH as it was before the chains became atomic and learned the function names after operators.
OLD = re.compile(
    rf"(?<![\w./@])(?:[+\-−±∓]\s*)?(?:(?:{pdf_content.FUNCTIONS})[ ]+)?{pdf_content.CHAIN}"
    rf"(?:\s*{pdf_content.OPERATOR}\s*(?:[+\-−±∓]\s*)?{pdf_content.CHAIN})*(?![\w/@]|\.[\w])"
)
ATOMIC = re.compile(OLD.pattern.replace(pdf_content.CHAIN, f"(?>{pdf_content.CHAIN})"))
ORDINARY = (
    "где a + b = c и sin x = 1", "При a=1, b=2.", "f(x) = 2x + 1", "ln x = 1", "Re p = 0", "sin 2x = 1",
    "cos θ = 1/2", "a_1 + a_2 = 10", "y = kx + b", "2 + 2 = 4", "a+b", "x = 1.", "Сумма 1+2+3.", "AB + CD = EF",
    "log x = 2", "2 sin x = 1", "a ≤ 5 и b ≥ 3.", "arctan x = π/4", "Найти x, если 2x + 3 = 7.", "e = 2,718.",
    "1.5 + 2 = 3.5", "S = πr²", "x₁ + x₂ = 5", "p → q", "5·3 = 15", "a ≠ b", "для a∈R.", "y′ = 2x", "|x| = 2",
    "x=1,y=2", "Цена 100 руб.", "Стр. 5-10.", "E = mc²", "", "   ", "Условие задачи без формул.",
)
FLAT_REASON = "Possible formula lost its structure; transcribe the whole expression as LaTeX"


def text(value, reasons=(), bbox=(10, 10, 150, 20), **extra):
    return {"kind": "text", "text": value, "bbox": list(bbox), "source": "pdf",
            "review_reasons": list(reasons), **extra}


def figure(bbox=(20, 40, 120, 140), reasons=(), **extra):
    return {"kind": "figure", "bbox": list(bbox), "source": "vector", "review_reasons": list(reasons),
            "file": "pdf-assets/page-001-figure-01.png", "crop": "pdf-assets/page-001-figure-01.png", **extra}


def page(*items, reasons=()):
    return {"page": 1, "width": 200, "height": 300, "preview": "pdf-assets/page-001.png",
            "crop": "pdf-assets/page-001.png", "review_reasons": list(reasons), "items": list(items)}


def extraction(*pages, review_required=False):
    return {"pages": list(pages), "warnings": [], "review_required": review_required}


class NormalizeTests(unittest.TestCase):
    def test_rows_with_operators_become_formulas(self):
        for source, expected in (
            ("sin x + cos x = 1", r"$\sin x + \cos x = 1$"),
            ("a = sin x + b", r"$a = \sin x + b$"),
            ("y = -cos x + sin x", r"$y = -\cos x + \sin x$"),
            ("где a + b = c и sin x = 1", r"где $a + b = c$ и $\sin x = 1$"),
            ("При a=1, b=2.", r"При $a=1$, $b=2$."),
            ("f(x) = 2x + 1", r"$f(x) = 2x + 1$"),
            ("ln x = 1", r"$\ln x = 1$"),
            ("Re p = 0", r"$\operatorname{Re}\, p = 0$"),
            ("Im z = 0", r"$\operatorname{Im}\, z = 0$"),
            ("sin(x) + cos(x) = 1", r"$\sin (x) + \cos (x) = 1$"),
            ("cos θ = 1/2", r"$\cos \theta = 1/2$"),
            ("x₁ + x₂ = 5", r"$x_{1} + x_{2} = 5$"),
            ("E = mc²", r"$E = mc^{2}$"),
            ("a ≤ 5 и b ≥ 3.", r"$a \le 5$ и $b \ge 3$."),
            ("x = 1.", r"$x = 1$."),
            ("AB + CD = EF", r"$AB + CD = EF$"),
            ("равно -2 + 3 = 1", r"равно $-2 + 3 = 1$"),
            ("-a + b = c", r"$-a + b = c$"),
            ("(-5) + 3 = -2", r"$(-5) + 3 = -2$"),
        ):
            with self.subTest(source=source):
                self.assertEqual(_normalize(source), expected)

    def test_a_function_is_recognized_after_every_operator(self):
        self.assertEqual([(match.start(), match.end()) for match in INLINE_MATH.finditer("sin x + cos x = 1")],
                         [(0, 17)])
        self.assertEqual(_normalize("sin x cos x = 0"), r"$\sin x$ $\cos x = 0$")  # as before: no operator between

    def test_flat_scripts_and_functions_without_argument_stay_plain(self):
        for source in ("x^2 + y^2 = r^2", "e^x = 1", "a_1 + a_2 = 10", "a_1 + 2", "sin x = cos", "sinθ = 1", "abc = 1",
                       "sin²x + cos²x = 1"):
            with self.subTest(source=source):
                self.assertEqual(_normalize(source), source)
        self.assertEqual(_normalize("Значение x^2=1 и y=2."), "Значение x^2=1 и $y=2$.")
        self.assertNotIn("x^$", _normalize("Значение x^2=1 и y=2."))

    def test_spaces_and_typography(self):
        self.assertEqual(_normalize("  a   =\t 1 \u00a0\n\u00a0“ответ”\u202f"), '$a = 1$\n"ответ"')
        self.assertEqual(_normalize("Цена $5 и «5»."), r"Цена \$5 и «5».")
        self.assertEqual(_normalize("  a   =  1\n\n$x$  ", math=True), "a = 1\n\n$x$")  # edited text keeps its LaTeX


class InlineMathTests(unittest.TestCase):
    def test_atomic_chains_match_what_the_plain_ones_did(self):
        for row in ORDINARY:
            with self.subTest(row=row):
                spans = [[match.span() for match in pattern.finditer(row)] for pattern in (OLD, ATOMIC)]
                self.assertEqual(spans[0], spans[1])
        # A chain that gave back a trailing bracket used to match a letter; the text stayed the same either way.
        for row in ("x|ы", "(a)|ы", "a = (b)ы"):
            with self.subTest(row=row):
                self.assertEqual(INLINE_MATH.sub(pdf_content._math_replacement, row),
                                 OLD.sub(pdf_content._math_replacement, row))

    def test_every_chain_of_the_pattern_is_atomic(self):
        chain = pdf_content.CHAIN
        self.assertNotIn(chain, INLINE_MATH.pattern.replace(f"(?>{chain})", ""))

    def test_long_letter_runs_are_matched_once(self):
        chain = pdf_content.CHAIN
        # The long inputs are tried only while every chain is atomic: otherwise this test would hang for hours.
        self.assertNotIn(chain, INLINE_MATH.pattern.replace(f"(?>{chain})", ""))
        for value in ("sin" * 30 + "ы", "sin" * 60 + "ы", "x+" * 100 + "1", "1" * 200 + "ы", "ab" * 100 + "ы",
                      "|(" * 100 + "ы", "a + " * 60 + "1"):
            with self.subTest(length=len(value)):
                start = time.perf_counter()
                _normalize(value)
                self.assertLess(time.perf_counter() - start, 1)


class PrepareContentTests(unittest.TestCase):
    def setUp(self):
        temporary = TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.work = Path(temporary.name)
        self.crops = []
        # A crop is cut from the rendered page with pymupdf; record the request instead.
        replaced = patch.object(pdf_content, "_crop", side_effect=self.crop)
        replaced.start()
        self.addCleanup(replaced.stop)

    def crop(self, work, page, item):
        self.crops.append(item["id"])
        return f"pdf-assets/{item['id']}.png"

    def prepare(self, extracted, review=None):
        return prepare_content(extracted, self.work, review)

    def draft(self):
        return json.loads((self.work / pdf_content.REVIEW_NAME).read_text(encoding="utf-8"))

    def confirmed(self, draft, **changes):
        """A deep copy of the draft that a reviewer filled in and confirmed."""
        review = json.loads(json.dumps(draft))
        review["pages"][0].update(confirmed=True, **changes)
        return review

    def stored(self, review, name="review.json"):
        path = self.work / name
        path.write_text(json.dumps(review, ensure_ascii=False), encoding="utf-8")
        return path

    def archives(self):
        return sorted(path.name for path in self.work.glob("pdf-review-*.json"))

    def test_clean_text_is_normalized_and_no_draft_is_written(self):
        extracted = extraction(page(text("где a + b = c и sin x = 1"), figure()))
        content = self.prepare(extracted)
        self.assertFalse(content["review_required"])
        self.assertNotIn("review_file", content)
        self.assertEqual(sorted(path.name for path in self.work.iterdir()), [])
        first, second = content["pages"][0]["items"]
        self.assertEqual((first["id"], first["text"], first["extracted_text"], first["review_reasons"]),
                         ("p001-i001", r"где $a + b = c$ и $\sin x = 1$", "где a + b = c и sin x = 1", []))
        self.assertEqual(second["id"], "p001-i002")
        self.assertNotIn("id", extracted["pages"][0]["items"][0])  # the extraction is not modified
        self.assertEqual(self.crops, [])

    def test_flat_math_gets_a_reason_and_a_draft(self):
        extracted = extraction(page(text("Значение x^2=1 и y=2.")))
        content = self.prepare(extracted)
        item = content["pages"][0]["items"][0]
        self.assertEqual(item["text"], "Значение x^2=1 и $y=2$.")
        self.assertEqual(item["review_reasons"], [FLAT_REASON])
        self.assertEqual(self.crops, ["p001-i001"])
        self.assertTrue(content["review_required"])
        self.assertEqual(content["review_file"], "pdf-review.json")
        self.assertEqual(self.draft(), {
            "version": 1, "source_fingerprint": _reference(extracted),
            "pages": [{"page": 1, "crop": "pdf-assets/page-001.png", "reasons": [], "confirmed": False,
                       "order": ["p001-i001"], "corrections": {"p001-i001": None}, "additions": [],
                       "items": [{"id": "p001-i001", "kind": "text", "bbox": [10, 10, 150, 20],
                                  "extracted": "Значение x^2=1 и y=2.", "proposed": "Значение x^2=1 и $y=2$.",
                                  "reasons": [FLAT_REASON], "crop": "pdf-assets/p001-i001.png"}]}],
        })
        for source in ("x^2 + y^2 = r^2", "sin x = cos", "a_1 + 2"):
            with self.subTest(source=source):
                content = self.prepare(extraction(page(text(source))))
                self.assertEqual(content["pages"][0]["items"][0]["review_reasons"], [FLAT_REASON])
        content = self.prepare(extraction(page(text("sinθ = 1"))))
        self.assertEqual(content["pages"][0]["items"][0]["review_reasons"],
                         [FLAT_REASON, "Text contains characters unsupported by the handwriting model: 'θ'"])

    def test_extraction_reasons_and_ambiguous_regions_are_listed(self):
        extracted = extraction(page(
            text("строка", reasons=["Read the source crop."]),
            text("может быть рисунок", bbox=(10, 30, 150, 40), kind_ambiguous=True),
            text("тоже", bbox=(10, 50, 150, 60), kind_ambiguous=True, reasons=["Raised or lowered spans."]),
            text("Смайл ☺", bbox=(10, 70, 150, 80)), text("", bbox=(10, 90, 150, 100)),
            figure(),
        ))
        content = self.prepare(extracted)
        self.assertEqual([item["review_reasons"] for item in content["pages"][0]["items"]], [
            ["Read the source crop."],
            ["Check whether the region is text or a figure"],
            ["Raised or lowered spans."],
            ["Text contains characters unsupported by the handwriting model: '☺'"],
            ["Empty text region"],
            [],
        ])
        self.assertTrue(content["review_required"])
        self.assertEqual(self.draft()["pages"][0]["order"], ["p001-i001", "p001-i002", "p001-i003", "p001-i004",
                                                             "p001-i005", "p001-i006"])
        self.assertEqual(self.crops, ["p001-i001", "p001-i002", "p001-i003", "p001-i004", "p001-i005"])

    def test_a_review_that_is_requested_without_regions_is_an_error(self):
        with self.assertRaisesRegex(ValueError, "PDF extraction requested review without identifying any pages"):
            self.prepare(extraction(page(text("Чистый текст.")), review_required=True))

    def test_a_filled_review_corrects_adds_and_reorders(self):
        extracted = extraction(page(text("x^2 = 1"), figure(), reasons=["Verify the reading order."]))
        first = self.prepare(extracted)
        self.assertTrue(first["review_required"])
        kept = (self.work / "pdf-review.json").read_bytes()
        review = self.confirmed(self.draft(), corrections={
            "p001-i001": {"kind": "text", "text": "  Решение:\n  $x^{2} = 1$  "},
        }, additions=[{"id": "p001-a001", "kind": "text", "bbox": [10, 200, 150, 210], "text": "Ответ: $x = 1$."}],
            order=["p001-a001", "p001-i001", "p001-i002"])
        content = self.prepare(extracted, self.stored(review))
        self.assertFalse(content["review_required"])
        added, corrected, picture = content["pages"][0]["items"]
        self.assertEqual((added["id"], added["text"], added["source"], added["reviewed"], added["review_reasons"]),
                         ("p001-a001", "Ответ: $x = 1$.", "review", True, []))
        self.assertEqual((corrected["text"], corrected["extracted_text"], corrected["reviewed"]),
                         ("Решение:\n$x^{2} = 1$", "x^2 = 1", True))
        self.assertEqual((picture["kind"], picture["file"]), ("figure", "pdf-assets/page-001-figure-01.png"))
        self.assertTrue(content["pages"][0]["reviewed"])
        self.assertEqual((self.work / "pdf-review.json").read_bytes(), kept)  # the draft of this extraction stays
        self.assertEqual(self.archives(), [])

    def test_an_ambiguous_region_becomes_a_figure_from_its_crop(self):
        extracted = extraction(page(text("рисунок?", kind_ambiguous=True)))
        self.prepare(extracted)
        review = self.confirmed(self.draft(), corrections={"p001-i001": {"kind": "figure"}})
        [item] = self.prepare(extracted, self.stored(review))["pages"][0]["items"]
        self.assertEqual((item["kind"], item["file"]), ("figure", "pdf-assets/p001-i001.png"))
        self.assertNotIn("text", item)

    def test_format_errors_of_a_review(self):
        addition = {"id": "p001-a001", "kind": "text", "bbox": [10, 200, 150, 210], "text": "Ответ."}
        extracted = extraction(page(text("x^2 = 1"), figure(reasons=["Read the source crop."]),
                                    reasons=["Verify the reading order."]))
        self.prepare(extracted)
        filled = self.confirmed(self.draft(), corrections={"p001-i001": {"kind": "text", "text": "$x^{2} = 1$"},
                                                           "p001-i002": {"kind": "figure"}},
                                additions=[addition], order=["p001-i001", "p001-i002", "p001-a001"])
        self.assertFalse(self.prepare(extracted, self.stored(filled))["review_required"])  # the base is accepted
        for name, change, message in (
            ("another version", lambda r: r.update(version=2), "Unsupported PDF review version"),
            ("another extraction", lambda r: r.update(source_fingerprint="0" * 64),
             "PDF review belongs to a different source extraction"),
            ("an extra key", lambda r: r.update(note="x"),
             "PDF review must contain exactly: pages, source_fingerprint, version"),
            ("a missing page", lambda r: r["pages"].clear(),
             "PDF review must include every page listed in the draft"),
            ("a changed crop", lambda r: r["pages"][0].update(crop=None), "PDF review page 1 may not change crop"),
            ("not confirmed", lambda r: r["pages"][0].update(confirmed=False),
             "PDF review page 1 requires confirmed=true after checking completeness and reading order"),
            ("a changed item", lambda r: r["pages"][0]["items"][0].update(proposed="x"),
             "PDF review page 1 may not change items"),
            ("a skipped region", lambda r: r["pages"][0]["corrections"].pop("p001-i002"),
             "PDF review page 1 corrections must cover all flagged regions and use only IDs on this page"),
            ("an unknown ID",
             lambda r: r["pages"][0]["corrections"].update({"p001-i009": {"kind": "text", "text": "x"}}),
             "PDF review page 1 corrections must cover all flagged regions and use only IDs on this page"),
            ("a correction without kind", lambda r: r["pages"][0]["corrections"].update({"p001-i001": {"text": "x"}}),
             "PDF review correction p001-i001 needs kind=text or kind=figure"),
            ("a correction with an extra key",
             lambda r: r["pages"][0]["corrections"].update({"p001-i001": {"kind": "text", "text": "x", "note": 1}}),
             "PDF review correction p001-i001 must contain exactly: kind, text"),
            ("an unclosed formula",
             lambda r: r["pages"][0]["corrections"].update({"p001-i001": {"kind": "text", "text": "$x = 1"}}),
             "PDF review correction p001-i001: A row has an unclosed $…$ formula"),
            ("a confirmed type changed",
             lambda r: r["pages"][0]["corrections"].update({"p001-i002": {"kind": "text", "text": "x"}}),
             "PDF review correction p001-i002 cannot change a confirmed region type"),
            ("a wrong order", lambda r: r["pages"][0].update(order=["p001-i002", "p001-i001", "p001-i001"]),
             "PDF review page 1 order must list every item on the page exactly once"),
            ("a wrong addition ID",
             lambda r: r["pages"][0]["additions"].append({**addition, "id": "a1"}),
             "PDF review addition on page 1 needs an ID such as p001-a001"),
            ("a non-numeric bbox",
             lambda r: r["pages"][0]["additions"].append({**addition, "bbox": ["a", 0, 1, 1]}),
             "PDF review addition on page 1 needs four finite bbox coordinates"),
            ("a bbox outside the page",
             lambda r: r["pages"][0]["additions"].append({**addition, "bbox": [0, 0, 300, 20]}),
             "PDF review addition on page 1 bbox is outside the PDF page or has zero area"),
            ("a flat bbox",
             lambda r: r["pages"][0]["additions"].append({**addition, "bbox": [10, 200, 150, 200]}),
             "PDF review addition on page 1 bbox is outside the PDF page or has zero area"),
            ("an addition without text",
             lambda r: r["pages"][0]["additions"].append({key: value for key, value in addition.items()
                                                          if key != "text"}),
             "PDF review addition on page 1 must contain exactly: bbox, id, kind, text"),
            ("a duplicate addition", lambda r: r["pages"][0]["additions"].extend([addition, addition]),
             "PDF review page 1 has a duplicate addition: p001-a001"),
        ):
            with self.subTest(name=name):
                review = json.loads(json.dumps(filled))
                change(review)
                with self.assertRaisesRegex(ValueError, re.escape(message)):
                    self.prepare(extracted, self.stored(review, f"{name}.json"))
        for name, source, message in (
            ("duplicate key", '"version": 1,', "Duplicate JSON key in PDF review: 'version'"),
            ("constant", '"confirmed": NaN', "Invalid JSON constant in PDF review: NaN"),
        ):
            with self.subTest(name=name):
                path = self.work / f"{name}.json"
                path.write_text("{" + source + json.dumps(filled, ensure_ascii=False)[1:], encoding="utf-8")
                with self.assertRaisesRegex(ValueError, re.escape(message)):
                    self.prepare(extracted, path)

    def test_an_unreadable_review_file_is_reported(self):
        path = self.work / "review.json"
        path.write_text("{not json", encoding="utf-8")
        with self.assertRaises(json.JSONDecodeError):
            self.prepare(extraction(page(text("x^2 = 1"))), path)

    def test_additions_need_a_flagged_page(self):
        extracted = extraction(page(text("x^2 = 1")))
        self.prepare(extracted)
        review = self.confirmed(self.draft(), corrections={"p001-i001": {"kind": "text", "text": "$x^{2} = 1$"}},
                                additions=[{"id": "p001-a001", "kind": "text", "bbox": [10, 200, 150, 210],
                                            "text": "Ответ."}], order=["p001-i001", "p001-a001"])
        with self.assertRaisesRegex(ValueError, "PDF review page 1 allows additions only when the extraction "
                                                "flagged the page itself"):
            self.prepare(extracted, self.stored(review))

    def test_a_draft_of_another_extraction_is_archived(self):
        first, second = extraction(page(text("x^2 = 1"))), extraction(page(text("y^2 = 4")))
        self.prepare(first)
        self.assertEqual(self.archives(), [])
        filled = self.draft()
        filled["pages"][0]["confirmed"] = True  # the reviewer worked on the first extraction
        self.stored(filled, "pdf-review.json")
        self.prepare(second)
        draft = self.draft()
        self.assertEqual((draft["source_fingerprint"], draft["pages"][0]["items"][0]["proposed"]),
                         (_reference(second), "y^2 = 4"))
        self.assertEqual(draft["pages"][0]["confirmed"], False)
        [name] = self.archives()
        self.assertRegex(name, r"pdf-review-\d{8}-\d{6}-\d{6}\.json")
        self.assertEqual(json.loads((self.work / name).read_text(encoding="utf-8")), filled)
        edited = self.draft()
        edited["pages"][0]["confirmed"] = True
        self.stored(edited, "pdf-review.json")
        self.prepare(second)
        self.assertEqual(self.draft(), edited)  # the draft in progress of the same extraction is kept
        self.assertEqual(self.archives(), [name])
        self.prepare(first)
        self.assertEqual(len(self.archives()), 2)
        self.assertEqual(self.draft()["source_fingerprint"], _reference(first))

    def test_an_unreadable_draft_is_left_alone(self):
        (self.work / "pdf-review.json").write_text("{not json", encoding="utf-8")
        self.assertTrue(self.prepare(extraction(page(text("x^2 = 1"))))["review_required"])
        self.assertEqual((self.work / "pdf-review.json").read_text(encoding="utf-8"), "{not json")
        self.assertEqual(self.archives(), [])

    def test_a_stale_review_at_the_draft_path_is_reported_and_set_aside(self):
        first, second = extraction(page(text("x^2 = 1"))), extraction(page(text("y^2 = 4")))
        self.prepare(first)
        self.stored(self.confirmed(self.draft()), "pdf-review.json")
        with self.assertRaisesRegex(ValueError, "PDF review belongs to a different source extraction"):
            self.prepare(second, self.work / "pdf-review.json")
        [name] = self.archives()
        self.assertTrue(json.loads((self.work / name).read_text(encoding="utf-8"))["pages"][0]["confirmed"])
        self.assertEqual(self.draft()["source_fingerprint"], _reference(second))


if __name__ == "__main__":
    unittest.main()
