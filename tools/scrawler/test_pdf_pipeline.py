"""Unit tests of the PDF → manuscript entry point.

No PDF is opened and no child is started: pdf_extract needs pymupdf, which only the export environment has,
so an empty module stands in for it, and the two stages are recorded.
"""
import contextlib
from datetime import datetime
from hashlib import file_digest
import io
import json
from pathlib import Path
import re
import sys
from tempfile import TemporaryDirectory
from types import ModuleType, SimpleNamespace
import unittest
from unittest.mock import patch

import generate

try:
    import pdf_extract  # noqa: F401
except ModuleNotFoundError:  # must be in place before pdf_pipeline imports pdf_extract
    stub = ModuleType("pdf_extract")
    stub.extract_pdf = None
    sys.modules["pdf_extract"] = stub
import pdf_pipeline  # noqa: E402

STROKE = {"width": 30, "height": 18, "baseline": 12}
ITEM_REASON = "OCR cannot reliably preserve formula structure. Read the visual formula."
NOTICE = "No references/my_line.npy and my_line.txt pair was found: the public sample {} is used.\n"


def extraction():
    """One page whose second region needs a transcription, as extract_pdf would describe it."""
    return {"pages": [{"page": 1, "width": 200, "height": 300, "preview": "pdf-assets/page-001.png",
                       "crop": "pdf-assets/page-001.png", "review_reasons": [], "items": [
        {"kind": "text", "text": "Условие", "bbox": [10, 10, 150, 20], "source": "pdf", "block": 1,
         "review_reasons": []},
        {"kind": "text", "text": "x^2 = 1", "bbox": [10, 30, 150, 40], "source": "ocr", "block": 1,
         "review_reasons": [ITEM_REASON], "crop": "pdf-assets/page-001-item-002.png"},
       ]}], "warnings": [], "review_required": True}


class PipelineTests(unittest.TestCase):
    def setUp(self):
        temporary = TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name).resolve()
        for module in (pdf_pipeline, generate):
            self.replace(module, "ROOT", self.root)
        self.work = self.root / "generations" / "задача" / "work"  # non-ASCII on purpose
        self.work.mkdir(parents=True)
        self.job = {"version": 1}
        self.args = SimpleNamespace(reference=None, reference_text=None)
        self.examples = self.root / "model" / "examples"
        self.examples.mkdir(parents=True)
        self.public, self.metadata = self.examples / "ref_hwr200.npy", self.examples / "ref_hwr200.json"
        self.public.write_bytes(b"public sample")
        self.metadata.write_text(json.dumps({"text": "Публичная строка"}), encoding="utf-8")
        self.snapshot = (self.work / "pdf-reference" / "sample.npy", self.work / "pdf-reference" / "sample.txt")

    def replace(self, owner, name, value):
        patched = patch.object(owner, name, value)
        patched.start()
        self.addCleanup(patched.stop)

    def digest(self, path):
        with path.open("rb") as stream:
            return file_digest(stream, "sha256").hexdigest()

    def main(self, *arguments):
        """main() with the command line and the output collected -> (exit code, stdout, stderr)."""
        stdout, stderr = io.StringIO(), io.StringIO()
        with patch.object(sys, "argv", ["pdf_pipeline.py", *arguments]), \
                contextlib.redirect_stdout(stdout), contextlib.redirect_stderr(stderr):
            code = pdf_pipeline.main()
        return code, stdout.getvalue(), stderr.getvalue()

    def start(self):
        """A job whose extraction waits for a review -> (the job folder, its work folder, the PDF)."""
        pdf = self.root / "вход" / "Источник.pdf"
        pdf.parent.mkdir()
        pdf.write_bytes(b"%PDF-1.4 fake")
        with patch.object(pdf_pipeline, "extract_pdf", return_value=extraction()) as extract:
            code, _, stderr = self.main("--input", str(pdf))
        self.assertEqual((code, stderr), (3, ""))
        job, = [path for path in (self.root / "generations").iterdir() if path != self.work.parent]
        extract.assert_called_once_with(job / "work" / "source.pdf", job / "work", ocr="auto", ocr_lang="rus+eng")
        return job, job / "work", pdf

    def filled(self, work, name):
        draft = json.loads((work / "pdf-review.json").read_text(encoding="utf-8"))
        draft["pages"][0].update(confirmed=True, corrections={"p001-i002": {"kind": "text", "text": "$x^{2} = 1$"}})
        path = work / name
        path.write_text(json.dumps(draft, ensure_ascii=False), encoding="utf-8")
        return path

    def test_the_lock_admits_one_conversion_and_is_released(self):
        with pdf_pipeline._lock(self.work):
            with self.assertRaisesRegex(ValueError, re.escape(f"Another conversion is using {self.work}.")):
                with pdf_pipeline._lock(self.work):
                    pass
        with pdf_pipeline._lock(self.work):
            pass
        self.assertTrue((self.work / ".pdf-job.lock").is_file())

    def test_a_job_is_created_together_with_generations(self):
        fresh = self.root / "свежая установка"  # no generations/ yet, as after a fresh installation
        pdf = fresh / "вход" / "Задача №5.pdf"
        today = f"{datetime.now():%Y-%m-%d}"
        with patch.object(pdf_pipeline, "ROOT", fresh):
            first = pdf_pipeline._new_job(pdf)
            self.assertEqual(first, fresh / "generations" / f"{today}_pdf_Задача_5" / "work")
            self.assertTrue(first.is_dir())
            self.assertEqual(pdf_pipeline._new_job(pdf), first.parent.with_name(first.parent.name + "_2") / "work")
            self.assertEqual(pdf_pipeline._new_job(fresh / "вход" / "%%%.pdf").parent.name, f"{today}_pdf_document")

    def test_the_public_sample_is_copied_into_the_job(self):
        stderr = io.StringIO()
        with contextlib.redirect_stderr(stderr):
            copied_sample, copied_text = pdf_pipeline._snapshot_reference(self.work, self.args, self.job)
        self.assertEqual((copied_sample, copied_text), self.snapshot)
        self.assertEqual(copied_sample.read_bytes(), b"public sample")
        self.assertEqual(copied_text.read_bytes(), "Публичная строка".encode("utf-8"))  # no BOM, no newline
        self.assertEqual(stderr.getvalue(), NOTICE.format(self.public))
        [sample_record, text_record] = self.job["reference"]
        self.assertEqual(sample_record, {"original": str(self.public), "sha256": self.digest(copied_sample)})
        self.assertEqual(text_record["sha256"], self.digest(copied_text))
        self.assertNotEqual(text_record["original"], str(copied_text))  # it was copied from a temporary file
        self.assertFalse(Path(text_record["original"]).exists())  # that is gone once the snapshot is made

    def test_the_personal_pair_is_preferred_and_an_explicit_pair_wins(self):
        references = self.root / "references"
        references.mkdir()
        (references / "my_line.npy").write_bytes(b"my sample")
        (references / "my_line.txt").write_text("Мой образец", encoding="utf-8")
        stderr = io.StringIO()
        with contextlib.redirect_stderr(stderr):
            pdf_pipeline._snapshot_reference(self.work, self.args, self.job)
        self.assertEqual((self.snapshot[0].read_bytes(), stderr.getvalue()), (b"my sample", ""))
        self.assertEqual([record["original"] for record in self.job["reference"]],
                         [str(references / "my_line.npy"), str(references / "my_line.txt")])
        own = SimpleNamespace(reference=self.root / "свой.npy", reference_text=self.root / "свой.txt")
        for path in (own.reference, own.reference_text):
            path.write_bytes(b"own")
        pdf_pipeline._snapshot_reference(self.work, own, self.job)
        self.assertEqual(self.snapshot[0].read_bytes(), b"own")
        self.assertEqual([record["original"] for record in self.job["reference"]],
                         [str(own.reference), str(own.reference_text)])

    def test_a_resumed_job_keeps_its_snapshot(self):
        with contextlib.redirect_stderr(io.StringIO()):
            pdf_pipeline._snapshot_reference(self.work, self.args, self.job)
        recorded = self.job["reference"]
        self.metadata.unlink()  # the default changed after the job was started
        self.assertEqual(pdf_pipeline._snapshot_reference(self.work, self.args, self.job), self.snapshot)
        self.assertEqual(self.job["reference"], recorded)

    def test_a_missing_reference_is_reported(self):
        self.public.unlink()
        with self.assertRaisesRegex(FileNotFoundError, "No references/my_line.npy and my_line.txt pair and no public "
                                "model/examples/ref_hwr200 sample were found. Pass --reference and --reference-text."):
            pdf_pipeline._snapshot_reference(self.work, self.args, self.job)
        self.assertEqual(self.job, {"version": 1})
        own = SimpleNamespace(reference=self.root / "свой.npy", reference_text=None)
        with self.assertRaisesRegex(ValueError, "Pass --reference and --reference-text together."):
            pdf_pipeline._snapshot_reference(self.work, own, self.job)
        own.reference_text = self.root / "свой.txt"
        with self.assertRaisesRegex(FileNotFoundError, re.escape(f"Handwriting reference is missing: {own.reference}")):
            pdf_pipeline._snapshot_reference(self.work, own, self.job)
        self.assertFalse(self.snapshot[0].exists())

    def test_a_new_job_stops_with_code_3_when_a_review_is_needed(self):
        job, work, pdf = self.start()
        self.assertEqual(job.name, f"{datetime.now():%Y-%m-%d}_pdf_Источник")
        self.assertEqual((work / "source.pdf").read_bytes(), b"%PDF-1.4 fake")
        self.assertEqual(json.loads((work / "pdf-job.json").read_text(encoding="utf-8")), {
            "version": 1, "input": str(pdf), "source_sha256": self.digest(work / "source.pdf"),
            "options": {"pages": 0, "min_size_factor": None, "ocr": "auto", "ocr_lang": "rus+eng", "seed": 42,
                        "margin_mm": 6, "check_seeds": 2},
            "runs": [{"arguments": ["--input", str(pdf)], "prepare_only": False}],
            "extraction_options": {"ocr": "auto", "ocr_lang": "rus+eng"},
        })
        self.assertEqual(json.loads((work / "pdf-extracted.json").read_text(encoding="utf-8")), extraction())
        draft = json.loads((work / "pdf-review.json").read_text(encoding="utf-8"))
        record = draft["pages"][0]
        self.assertEqual((record["confirmed"], record["corrections"]), (False, {"p001-i002": None}))
        self.assertFalse((work / "pdf-reference").exists())  # nothing beyond the review is started
        self.assertFalse((job / "output").exists())

    def test_a_reviewed_job_runs_both_stages_and_keeps_the_applied_review(self):
        job, work, _ = self.start()
        review = self.filled(work, "заполненная сверка.json")
        calls = []

        def run(script, interpreter, arguments, cwd):
            calls.append((script, interpreter, arguments, cwd))
            if script == "ink_worker.py":
                cache = {"items": {"text": {"Условие": [STROKE]}, "math": {"x^{2} = 1": [STROKE]}}}
                (work / "ink-cache.json").write_text(json.dumps(cache), encoding="utf-8")

        with patch.object(pdf_pipeline, "_run", run):
            code, stdout, stderr = self.main("--resume", str(job), "--review-file", str(review), "--prepare-only")
            self.assertEqual((code, stderr), (0, NOTICE.format(self.public)))
            self.assertEqual(stdout, f"Job: {job}\nPer-page TXT: {work}\n")
            self.assertEqual((calls[0][0], calls[0][1], calls[0][3]),
                             ("ink_worker.py", pdf_pipeline.PYTHON, pdf_pipeline.MODEL))
            self.assertEqual([str(value) for value in calls[0][2][2:]],
                             [str(work / "pdf-flow.scrawler"), "--ref", str(work / "pdf-reference/sample.npy"),
                              "--ref-text", str(work / "pdf-reference/sample.txt")])
            self.assertEqual((calls[1][0], calls[1][1], calls[1][3]), ("export.py", sys.executable, self.root))
            self.assertEqual([str(value) for value in calls[1][2]],
                             [str(work / "page_01.txt"), "--seed", "42", "--margin-mm", "6", "--check-seeds", "2",
                              "--size-factor", "1.0", "--density", "1.0", "--check-only"])
            self.assertEqual((work / "page_01.txt").read_text(encoding="utf-8"), (
                "// @page id=01 format=A4\n// @block id=B0001 role=calculation\nУсловие\n$x^{2} = 1$\n// @endblock\n"
            ))
            self.assertEqual((work / "pdf-review-applied.json").read_bytes(), review.read_bytes())
            manifest = json.loads((work / "pdf-job.json").read_text(encoding="utf-8"))
            self.assertEqual(manifest["runs"][1:], [{"arguments": ["--resume", str(job), "--review-file", str(review),
                                                     "--prepare-only"], "prepare_only": True}])
            self.assertEqual(manifest["reference"][0]["original"], str(self.public))
            # Without --review-file the applied review of the same extraction is used again.
            code, stdout, stderr = self.main("--resume", str(job))
            self.assertEqual((code, stderr), (0, ""))
            self.assertEqual(stdout, f"Job: {job}\nPer-page TXT: {work}\nPDF: {job / 'output' / 'pages.pdf'}\n")
            self.assertEqual(calls[2][2], calls[0][2])  # the same reference snapshot
            self.assertEqual(calls[3][2], calls[1][2][:-1])  # the same export without --check-only
            manifest = json.loads((work / "pdf-job.json").read_text(encoding="utf-8"))
            self.assertEqual(manifest["runs"][2:], [{"arguments": ["--resume", str(job)], "prepare_only": False}])

    def test_an_existing_output_and_a_foreign_job_are_rejected(self):
        job, _, _ = self.start()
        (job / "output").mkdir()
        code, stdout, stderr = self.main("--resume", str(job))
        self.assertEqual((code, stdout), (1, f"Job: {job}\n"))
        self.assertEqual(stderr, f"ERROR: Output already exists at {job / 'output'}. Start a new job to preserve it.\n")
        elsewhere = self.root / "generations" / "чужая"
        elsewhere.mkdir()
        code, _, stderr = self.main("--resume", str(elsewhere))
        self.assertEqual(code, 1)
        self.assertEqual(stderr, "ERROR: --resume must name a job directory containing work/pdf-job.json.\n")
        code, _, stderr = self.main("--input", str(self.root / "нет.pdf"))
        self.assertEqual(code, 1)
        self.assertEqual(stderr, "ERROR: Pass an existing .pdf file as --input.\n")

    def test_messages_with_non_ascii_text_are_written_in_utf8(self):
        streams = [io.TextIOWrapper(io.BytesIO(), encoding="cp1251") for _ in range(2)]
        self.replace(sys, "stdout", streams[0])
        self.replace(sys, "stderr", streams[1])
        work = self.root / "generations" / "ワーク" / "work"  # cannot be written in cp1251 at all
        work.mkdir(parents=True)
        (work / "pdf-job.json").write_text("{}", encoding="utf-8")
        with pdf_pipeline._lock(work), patch.object(sys, "argv", ["pdf_pipeline.py", "--resume", str(work.parent)]):
            code = pdf_pipeline.main()
        self.assertEqual(code, 1)
        for stream in streams:
            self.assertEqual(stream.encoding, "utf-8")
            stream.flush()
        self.assertEqual(streams[0].buffer.getvalue().decode("utf-8").splitlines(), [f"Job: {work.parent}"])
        self.assertEqual(streams[1].buffer.getvalue().decode("utf-8").splitlines(),
                         [f"ERROR: Another conversion is using {work}."])


if __name__ == "__main__":
    unittest.main()
