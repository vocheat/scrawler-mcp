"""Unit and official SDK STDIO tests for the local MCP server."""

import asyncio
import base64
import contextlib
import csv
from datetime import timedelta
from importlib.util import find_spec
import io
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

sdk = find_spec("mcp")
if sdk is None or sdk.origin is None or find_spec("PIL") is None:
    raise unittest.SkipTest("Install the MCP script dependencies to run these tests.")

from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client
from mcp.types import ImageContent
from PIL import Image

import mcp_server
import runtime


PAGE = """// @page id=01 format=A4
// @block id=B01 role=setup task=12
12
Условие $x^2=1$.
// @endblock
"""
FORMULA = {"page": 1, "text": "x^2=1"}  # part of the fragment "x^2=1." with its full stop
TOOLS = {"validate_pages", "generate_pages", "inspect_image", "redraw_fragments"}


def report(page_count):
    return {"seed": 42, "pages": [{} for _ in range(page_count)],
            "recognition_warnings": [], "quality": {"summary": {}, "flagged": []}}


def checkout(temporary) -> StdioServerParameters:
    """The server over stdio in a temporary checkout, which holds the public sample."""
    model = Path(temporary) / "model/examples"
    model.mkdir(parents=True)
    (model / "ref_hwr200.npy").touch()
    (model / "ref_hwr200.json").write_text('{"text": "Пробная строка"}', encoding="utf-8")
    return StdioServerParameters(command=sys.executable,
                                 args=["-B", "-c", STDIO_FIXTURE, str(Path(__file__).resolve().parent), temporary])


def picture(result, index):
    return Image.open(io.BytesIO(base64.b64decode(result.content[index].data)))


async def running(pid):
    """Whether a process still exists, polling briefly because a killed process needs a moment to go."""
    if sys.platform == "win32":
        tasklist = Path(os.environ["SystemRoot"]) / "System32/tasklist.exe"
        for _ in range(20):
            output = subprocess.check_output([str(tasklist), "/FI", f"PID eq {pid}", "/FO", "CSV", "/NH"])
            entries = csv.reader(output.decode(errors="replace").splitlines())
            if not any(row[1:2] == [str(pid)] for row in entries):
                return False
            await asyncio.sleep(0.5)
        return True
    for _ in range(20):
        try:
            os.kill(pid, 0)
        except ProcessLookupError:
            return False
        except PermissionError:
            pass
        await asyncio.sleep(0.5)
    return True


async def end(*pids):
    """Never leave a process of a test behind, whatever it found."""
    for pid in pids:
        with contextlib.suppress(OSError, subprocess.SubprocessError):
            if sys.platform == "win32":
                taskkill = Path(os.environ["SystemRoot"]) / "System32/taskkill.exe"
                subprocess.run([str(taskkill), "/T", "/F", "/PID", str(pid)], stdout=subprocess.DEVNULL,
                               stderr=subprocess.DEVNULL, timeout=30, creationflags=subprocess.CREATE_NO_WINDOW)
            else:
                os.kill(pid, signal.SIGKILL)


class LocalToolsTest(unittest.TestCase):
    def setUp(self):
        temporary = TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name).resolve()
        patched = patch.object(mcp_server, "ROOT", self.root)
        patched.start()
        self.addCleanup(patched.stop)

    def test_generator_needs_the_model_environment_and_uv(self):
        with patch.object(mcp_server, "tool_path", lambda name: None):
            with self.assertRaisesRegex(RuntimeError, "Missing model/.venv, uv"):
                mcp_server.generator_path()
            python = runtime.environment_python(self.root / "model/.venv")
            python.parent.mkdir(parents=True)
            python.touch()
            with self.assertRaisesRegex(RuntimeError, "Missing uv"):
                mcp_server.generator_path()
        command = mcp_server.generator_path()
        self.assertEqual(command[:3], [sys.executable, "-X", "utf8"])
        self.assertTrue(command[3].endswith("generate.py"))

    def test_source_validation_requires_exactly_one_explicit_page(self):
        self.assertEqual(mcp_server.validate_sources([PAGE]), [])
        no_header = PAGE.split("\n", 1)[1]
        invalid_figure = PAGE + "// @figure id=F1 anchor=other"
        second_page = PAGE.replace("id=01", "id=02")
        incomplete_math = PAGE.replace("x^2=1$", "x^2=1")
        errors = mcp_server.validate_sources([no_header, invalid_figure, PAGE + second_page, incomplete_math])
        self.assertEqual(len(errors), 4)
        self.assertIn("page_01.txt:1:", errors[0])
        self.assertIn("anchor", errors[1])
        self.assertIn("one @page", errors[2])
        self.assertIn("Unclosed LaTeX", errors[3])

    def test_reference_default_fallback_and_custom_path_boundary(self):
        examples = self.root / "model/examples"
        examples.mkdir(parents=True)
        (examples / "ref_hwr200.npy").touch()
        (examples / "ref_hwr200.json").write_text('{"text": "Пример"}', encoding="utf-8")
        self.assertEqual(mcp_server.reference_files(None)[0], "public_hwr200")

        refs = self.root / "references"
        refs.mkdir()
        (refs / "my_line.npy").touch()
        self.assertEqual(mcp_server.reference_files(None)[0], "public_hwr200")
        (refs / "my_line.txt").write_text("Мой образец", encoding="utf-8")
        self.assertEqual(mcp_server.reference_files(None)[0], "personal")
        self.assertEqual(mcp_server.reference_files("my_line")[0], "custom")
        with self.assertRaises(ValueError):
            mcp_server.reference_files("../my_line")
        for name in ("CON", "nul", "com1", "LPT9", "AUX", "Prn"):  # names Windows keeps for devices
            with self.subTest(name=name), self.assertRaisesRegex(ValueError, "simple base name"):
                mcp_server.reference_files(name)
        with self.assertRaisesRegex(ValueError, "Expected references/console"):  # not reserved, just missing
            mcp_server.reference_files("console")

    def test_job_creation_is_unique_and_an_incomplete_export_cannot_pass(self):
        job = mcp_server.create_job("Проба / текст")
        other = mcp_server.create_job("Проба / текст")
        self.assertNotEqual(job, other)
        self.assertEqual(job.parent, self.root / "generations")
        work = job / "work"
        work.mkdir()
        (work / "layout-report.json").write_text(json.dumps(report(1)), encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "complete set"):
            mcp_server.finish(job, {}, 1, False)
        for job_id, filename in (("../../other", "page1.png"), (job.name, "../reference/sample.png"),
                                 (job.name, "attempt-1/../../request.json"), (job.name, "work/review-sheet.png")):
            with self.subTest(filename=filename), self.assertRaises(ValueError):
                mcp_server.artifact_png(job_id, filename)

    def test_fragments_are_found_by_text_row_and_pixel_box(self):
        piece = lambda kind, text, variant, box: {"kind": kind, "text": text, "variant": variant, "box_mm": box}
        report = {"pages": [{"rows": [
            {"pieces": [piece("math", "12", 0, [10, 6, 20, 9.7])]},
            {"pieces": [piece("text", "Ответ:", 0, [8, 10, 30, 15]), piece("math", "x=1.", 0, [56, 10.4, 71.4, 15.4])]},
            {"pieces": [piece("text", "Ответ:", 1, [8, 20, 30, 25])]},
        ]}]}
        cache = {"math": {"12": [{}], "x=1.": [{}]}, "text": {"Ответ:": [{}, {}]}}

        def resolve(*fragments, strokes=cache, pages=report):
            return [(found["page"], found["kind"], found["text"], found["variant"]) for found in
                    mcp_server.resolve_fragments(pages, strokes, [mcp_server.Fragment(**f) for f in fragments])]

        self.assertEqual(resolve({"page": 1, "text": "x=1"}), [(1, "math", "x=1.", 0)])  # part of the only longer text
        self.assertEqual(resolve({"page": 1, "text": "Ответ:"}), [(1, "text", "Ответ:", 0), (1, "text", "Ответ:", 1)])
        self.assertEqual(resolve({"page": 1, "text": "Ответ:", "variant": 1}), [(1, "text", "Ответ:", 1)])
        self.assertEqual(resolve({"page": 1, "row": 1}), [(1, "text", "Ответ:", 0), (1, "math", "x=1.", 0)])
        self.assertEqual(resolve({"page": 1, "row": 2, "variant": 1}), [(1, "text", "Ответ:", 1)])  # variant narrows a row
        # Pixels of the 2480 × 3508 page PNG: around the formula, 56–71 mm from the left, and the whole page.
        self.assertEqual(resolve({"page": 1, "box": [700, 100, 900, 200]}), [(1, "math", "x=1.", 0)])
        self.assertEqual(resolve({"page": 1, "box": [0, 0, 2480, 3508], "variant": 1}), [(1, "text", "Ответ:", 1)])
        self.assertEqual(resolve({"page": 1, "row": 0}, {"page": 1, "row": 1}, {"page": 1, "text": "x=1."}),
                         [(1, "math", "12", 0), (1, "text", "Ответ:", 0), (1, "math", "x=1.", 0)])  # each of them once
        failures = (
            ({"page": 1, "text": "нет"}, "No fragment on page 1 .*row 0: 12; row 1: Ответ:; row 1: x=1\\.", cache),
            ({"page": 1, "text": "1"}, "'1' is part of more than one fragment: '12' \\(row 0, variant 0\\); "
                                      "'x=1\\.' \\(row 1, variant 0\\)\\. Name the text exactly", cache),
            ({"page": 1, "text": " "}, "must not be blank", cache),
            ({"page": 2, "row": 0}, "no page 2", cache),
            ({"page": 1, "text": "Ответ:", "row": 1}, "exactly one of text, row or box", cache),
            ({"page": 1, "text": "Ответ:", "variant": 5}, "text 'Ответ:' is drawn in variant \\[0, 1\\]", cache),
            ({"page": 1, "row": 2, "variant": 0}, "row 2 is drawn in variant \\[1\\], not in variant 0", cache),
            ({"page": 1, "box": [700, 100, 900, 200], "variant": 1}, "the box is drawn in variant \\[0\\]", cache),
            ({"page": 1, "row": 9}, "No fragment on page 1", cache),
            ({"page": 1, "box": [0, 0, 0, 10]}, "box must be nonempty", cache),
            ({"page": 1, "row": 0}, "cache has no variant 0 of math '12'", {"math": {}, "text": {}}),
        )
        for fragment, message, strokes in failures:
            with self.subTest(fragment=fragment), self.assertRaisesRegex(ValueError, message):
                resolve(fragment, strokes=strokes)

        # One call draws again at most 12 distinct fragments, whatever the request looks like.
        many = {"pages": [{"rows": [{"pieces": [piece("math", f"f{i}", 0, [10, i * 10 + 6, 20, i * 10 + 9])]}
                                    for i in range(13)]}]}
        strokes = {"math": {f"f{i}": [{}] for i in range(13)}}
        self.assertEqual(len(resolve(*[{"page": 1, "row": i} for i in range(12)], strokes=strokes, pages=many)), 12)
        for request in ([{"page": 1, "row": i} for i in range(13)], [{"page": 1, "box": [0, 0, 2480, 3508]}]):
            with self.subTest(request=len(request)), self.assertRaisesRegex(
                    ValueError, "13 distinct fragments are named; one call draws again at most 12.*call again"):
                resolve(*request, strokes=strokes, pages=many)

    def test_queued_redraw_uses_the_latest_rows_boxes_cache_and_scale(self):
        job = mcp_server.create_job("Queued redraw")
        work, output = job / "work", job / "output"
        work.mkdir()
        (work / "request.json").write_text(json.dumps({
            "source_paths": ["page_01.txt"], "seed": 42, "margin_mm": 6,
        }), encoding="utf-8")

        def piece(text, box, variant=0):
            return {"kind": "text", "text": text, "box_mm": box, "variant": variant}

        lead = piece("Lead", [10, 10, 30, 15])
        row_box, selected_box = [10, 20, 20, 25], [30, 30, 40, 35]
        before = [[lead], [piece("One", row_box)], [piece("Two", selected_box)],
                  [piece("Three", [30, 40, 40, 45])]]
        after = [[lead, piece("One", [35, 10, 45, 15])], [piece("Two", row_box)],
                 [piece("Three", selected_box, variant=1)]]

        def publish(rows, size_factor, density):
            layout = {"pages": [{"rows": [{"pieces": row} for row in rows]}],
                      "size_factor": size_factor, "density": density}
            cache = {item["text"]: [{}] * (item["variant"] + 1) for row in rows for item in row}
            (work / "layout-report.json").write_text(json.dumps(layout), encoding="utf-8")
            (work / "ink-cache.json").write_text(json.dumps({"items": {"text": cache}}), encoding="utf-8")
            output.mkdir()
            for name in ("pages.pdf", "page1.pdf", "page1.svg"):
                (output / name).write_bytes(b"export")
            Image.new("1", mcp_server.PNG_SIZE, 1).save(output / "page1.png")

        publish(before, 0.97, 0.88)

        async def redraw_twice():
            first_running, second_waiting = asyncio.Event(), asyncio.Event()

            class ObservableLock(asyncio.Lock):
                async def acquire(self):
                    if self.locked():
                        second_waiting.set()
                    return await super().acquire()

            async def generator(command, log, timeout):
                if log.name == "redraw-1.log":
                    # Let the second call queue while the first still holds both locks and the old files exist.
                    first_running.set()
                    await second_waiting.wait()
                    log.write_text("layout.FitError: Cannot fit the requested A4 pages.\n"
                                   "ERROR: Layout or export failed (1).\n", encoding="utf-8")
                    return 1  # the first redraw retries without its previous scale
                (work / "rejected.json").unlink()
                publish(after, 0.91, 0.82)
                return 0

            with (patch.object(mcp_server, "GENERATION_LOCK", ObservableLock()),
                  patch.object(mcp_server, "generator_path", return_value=["generate"]),
                  patch.object(mcp_server, "run_generator", generator)):
                async with asyncio.timeout(10), asyncio.TaskGroup() as group:
                    first = group.create_task(mcp_server.redraw_fragments(
                        job.name, [mcp_server.Fragment(page=1, text="Lead"),
                                   mcp_server.Fragment(page=1, text="Three")], max_side=400))
                    await first_running.wait()
                    second = group.create_task(mcp_server.redraw_fragments(
                        job.name, [mcp_server.Fragment(page=1, row=1),
                                   mcp_server.Fragment(page=1, box=(350, 350, 475, 415))], max_side=400))
            return first.result(), second.result()

        first, second = asyncio.run(redraw_twice())
        self.assertFalse(first.isError, first.structuredContent)
        self.assertTrue(first.structuredContent["scale_released"])
        self.assertFalse(second.isError, second.structuredContent)
        data = second.structuredContent
        self.assertEqual([(item["text"], item["variant"], item["row"], item["box_mm"]) for item in data["redrawn"]],
                         [("Two", 0, 1, row_box), ("Three", 1, 2, selected_box)])
        self.assertEqual((data["size_factor_before"], data["density_before"]), (0.91, 0.82))
        command = json.loads((work / "redraw-3.json").read_text(encoding="utf-8"))["command"]
        start = command.index("--size-factor")
        self.assertEqual(command[start:start + 4], ["--size-factor", "0.91", "--density", "0.82"])

    def test_the_previous_pages_are_archived_and_numbering_goes_on_after_a_failed_run(self):
        job = mcp_server.create_job("Проба")
        work, output = job / "work", job / "output"
        work.mkdir()
        with self.assertRaisesRegex(ValueError, "no rendered pages"):
            mcp_server.archive_output(job)
        output.mkdir()
        (output / "page1.png").write_bytes(b"png")
        (work / "layout-report.json").write_text("{}", encoding="utf-8")
        (work / "ink-cache.json").write_text('{"items": {}}', encoding="utf-8")  # kept, so that a redraw can be undone
        (work / "review-sheet-2.png").write_bytes(b"png")

        self.assertEqual(mcp_server.archive_output(job), (1, work / "attempt-1"))
        self.assertFalse(output.exists() or (work / "review-sheet-2.png").exists())  # the next run writes its own
        self.assertEqual(sorted(path.name for path in (work / "attempt-1").iterdir()),
                         ["ink-cache.json", "layout-report.json", "page1.png", "review-sheet-2.png"])
        self.assertEqual((work / "attempt-1/ink-cache.json").read_text(encoding="utf-8"), '{"items": {}}')
        self.assertTrue((work / "ink-cache.json").is_file())  # copied, not moved: the next run goes on with it
        self.assertEqual(mcp_server.archive_output(job), (2, None))  # that run failed: nothing new to keep
        (work / "redraw-2.json").write_text("{}", encoding="utf-8")  # the tool noted the run
        output.mkdir()
        self.assertEqual(mcp_server.archive_output(job), (3, work / "attempt-3"))

    def test_the_request_of_a_redraw_names_the_fragments_and_its_run(self):
        work = self.root / "work"
        work.mkdir()
        piece = {"page": 1, "kind": "math", "text": "x=1.", "variant": 0}

        self.assertEqual(mcp_server.write_rejected(work, [piece], 1), [])
        first = json.loads((work / "rejected.json").read_text(encoding="utf-8"))
        self.assertEqual(first, [{"kind": "math", "text": "x=1.", "variant": 0, "note": "redraw 1, page 1"}])
        self.assertEqual(mcp_server.write_rejected(work, [piece], 2), first)  # what the interrupted run left behind
        second = json.loads((work / "rejected.json").read_text(encoding="utf-8"))
        self.assertNotEqual(first, second)  # ink.py keeps applied requests apart by their content
        (work / "rejected.json").write_text("not json", encoding="utf-8")
        self.assertEqual(mcp_server.write_rejected(work, [piece], 3), "not json")

    def test_the_log_names_the_cause_and_what_to_change(self):
        log = self.root / "generation.log"

        def summary(text, failed=True):
            log.write_text(text, encoding="utf-8")
            return mcp_server.log_summary(log, failed=failed)

        fit = ("Symbols the classifier does not check: α β\nTraceback (most recent call last):\n"
               "  File \"tools/scrawler/export.py\", line 228, in <module>\n"
               "layout.FitError: Cannot fit the requested A4 pages. Page 2: Too wide at this size: a+b=c\n"
               "ERROR: Layout or export failed (1).\n")
        found = summary(fit)
        self.assertEqual(found["summary"], "ERROR: Layout or export failed (1).")
        self.assertEqual(found["reason"], "Cannot fit the requested A4 pages. Page 2: Too wide at this size: a+b=c")
        self.assertEqual(found["unchecked_symbols"], ["α", "β"])
        self.assertIn("split the material over more pages", found["advice"])
        self.assertIn("Add a break with \\qquad", found["advice"])  # the cause inside gets its advice as well
        self.assertFalse(found["cache_rebuilt"])
        self.assertTrue(mcp_server.layout_failed_at_fixed_scale(log))
        causes = (
            ("ValueError: Unsupported handwriting characters in 'x': {'☾'}\nERROR: Handwriting generation failed (1).\n",
             "Unsupported handwriting characters in 'x': {'☾'}", "Replace the characters the reason lists."),
            ("ValueError: Missing mathematical symbols ['∑'] in 'x'\nERROR: Handwriting generation failed (1).\n",
             "Missing mathematical symbols ['∑'] in 'x'", "Replace the symbols the reason lists."),
            ("RuntimeError: Invalid formula: \\frac{1\nERROR: Handwriting generation failed (1).\n",
             "Invalid formula: \\frac{1", "Correct the LaTeX of the formulas the reason names."),
            ("ValueError: Invalid formulas, correct the LaTeX: 'a_'; '\\frac'\nERROR: Handwriting generation failed (1).\n",
             "Invalid formulas, correct the LaTeX: 'a_'; '\\frac'", "Correct the LaTeX of the formulas the reason names."),
            ("ValueError: ink-cache.json is damaged: not valid JSON (Expecting value: line 1 column 1 (char 0)). "
             "Move it away to draw everything anew.\nERROR: Handwriting generation failed (1).\n",
             "ink-cache.json is damaged: not valid JSON (Expecting value: line 1 column 1 (char 0)). "
             "Move it away to draw everything anew.", mcp_server.DAMAGED_CACHE),
        )
        for text, reason, advice in causes:
            with self.subTest(reason=reason):
                found = summary(text)
                self.assertEqual((found["reason"], found["advice"]), (reason, advice))
                self.assertFalse(mcp_server.layout_failed_at_fixed_scale(log))
        # A cause that carries another one inside gets both advices: the line is too wide, and the seed check found it.
        found = summary("layout.FitError: Geometry check failed for seed 43. Page 1: Too wide at this size: x\n"
                        "ERROR: Layout or export failed (1).\n")
        self.assertEqual(found["reason"], "Geometry check failed for seed 43. Page 1: Too wide at this size: x")
        self.assertEqual(found["advice"], "Add a break with \\qquad or \\quad before the named line, or shorten it. "
                         "Use a smaller check_seeds or change the layout; resume_job_id continues this job with the "
                         "strokes made so far.")
        self.assertFalse(mcp_server.layout_failed_at_fixed_scale(log))
        near = summary("layout.FitError: Cannot fit the requested A4 pages. Page 1: Too wide alongside figure: x\n"
                       "ERROR: Layout or export failed (1).\n")
        self.assertIn("use a smaller width_pct", near["advice"])
        self.assertTrue(mcp_server.layout_failed_at_fixed_scale(log))

        alone = summary("ERROR: Layout or export failed (1).\n")  # nothing in the log names a cause
        self.assertEqual((alone["summary"], alone["unchecked_symbols"]), ("ERROR: Layout or export failed (1).", []))
        self.assertNotIn("reason", alone)
        self.assertNotIn("advice", alone)
        self.assertFalse(mcp_server.layout_failed_at_fixed_scale(log))
        plain = summary("ERROR: --margin-mm must be between 5 and 15.\n")
        self.assertEqual((plain["reason"], plain["advice"]), ("--margin-mm must be between 5 and 15.", None))
        fine = summary("Symbols the classifier does not check: α\n1 A4 pages. Geometry checked for seeds [42].\n",
                       failed=False)
        self.assertEqual((fine["summary"], fine["unchecked_symbols"]),
                         ("1 A4 pages. Geometry checked for seeds [42].", ["α"]))
        self.assertNotIn("reason", fine)

        # What ink.py says at the start: a new cache draws everything again; a fragment that is merely missing does not.
        self.assertTrue(summary("Drawn anew anyway (cache rebuilt): math 'x^2=1.'\n1 A4 pages.\n")["cache_rebuilt"])
        self.assertFalse(summary("Drawn anew anyway (not in the cache yet): math 'x^2=1.'\n1 A4 pages.\n")["cache_rebuilt"])
        with patch.object(mcp_server, "LOG_WINDOW", 120):  # a long log: its start is read as well as its end
            long = "Drawn anew anyway (cache rebuilt): math 'x'\n" + "i/999 math: y\n" * 30 + "1 A4 pages.\n"
            found = summary(long)
            self.assertEqual((found["cache_rebuilt"], found["summary"]), (True, "1 A4 pages."))
        self.assertEqual(mcp_server.log_summary(self.root / "missing.log"), {})

    def test_the_report_in_the_answer_leaves_out_the_polygons_and_names_unchecked_symbols(self):
        job = mcp_server.create_job("Проба")
        work, output = job / "work", job / "output"
        work.mkdir()
        output.mkdir()
        for name in ("pages.pdf", "page1.png", "page1.svg", "page1.pdf"):
            (output / name).write_bytes(b"x")
        (work / "review-sheet.png").write_bytes(b"png")
        report = {"pages": [{"rows": [{"polygons": [[[0, 0], [1, 0], [1, 1]]], "pieces": []}]}],
                  "quality": {"unchecked_symbols": ["α"], "flagged": [], "summary": {}}}
        (work / "layout-report.json").write_text(json.dumps(report), encoding="utf-8")
        finished = mcp_server.finish(job, {"unchecked_symbols": ["α", "β"]}, 1, False)
        self.assertEqual(finished["unchecked_symbols"], ["α"])  # the report names them
        self.assertEqual(finished["review_sheets"], [str(work / "review-sheet.png")])
        self.assertEqual(finished["report"]["pages"][0]["rows"][0], {"pieces": []})  # no stroke polygons in the answer
        saved = json.loads((work / "layout-report.json").read_text(encoding="utf-8"))
        self.assertEqual(saved["pages"][0]["rows"][0]["polygons"], [[[0, 0], [1, 0], [1, 1]]])  # the file keeps them
        del report["quality"]["unchecked_symbols"]  # an earlier export.py leaves them in the log only
        (work / "layout-report.json").write_text(json.dumps(report), encoding="utf-8")
        self.assertEqual(mcp_server.finish(job, {"unchecked_symbols": ["α", "β"]}, 1, False)["unchecked_symbols"],
                         ["α", "β"])
        self.assertEqual(mcp_server.finish(job, {}, 1, False)["unchecked_symbols"], [])

    def test_the_lock_between_processes_is_held_by_one_at_a_time(self):
        held = mcp_server.take_generation_lock()
        try:
            with self.assertRaisesRegex(mcp_server.Busy, "Another Scrawler process is generating"):
                mcp_server.take_generation_lock()
        finally:
            held.close()
        mcp_server.take_generation_lock().close()  # free again with the handle
        self.assertTrue((self.root / "generations" / ".generation.lock").is_file())

    def test_redraw_reports_busy_before_reading_a_missing_layout(self):
        job = mcp_server.create_job("Busy redraw")
        work = job / "work"
        work.mkdir()
        (work / "request.json").write_text("{}", encoding="utf-8")

        async def redraw():
            return await mcp_server.redraw_fragments(job.name, [mcp_server.Fragment(page=1, row=0)])

        with patch.object(mcp_server, "GENERATION_LOCK", asyncio.Lock()):
            with mcp_server.take_generation_lock():
                busy = asyncio.run(redraw())
            missing = asyncio.run(redraw())

        self.assertTrue(busy.isError)
        self.assertEqual(busy.structuredContent["code"], "busy")
        self.assertTrue(missing.isError)
        self.assertEqual(missing.structuredContent["code"], "job_error")
        self.assertIn("no work/layout-report.json", missing.structuredContent["message"])

    @unittest.skipUnless(sys.platform == "win32", "job objects exist on Windows only")
    def test_the_windows_job_is_made_once_and_ends_its_processes_with_its_handle(self):
        mcp_server._job.clear()
        self.addCleanup(mcp_server._job.clear)
        job = mcp_server.generator_job()
        self.assertIsInstance(job, mcp_server.WindowsJob)
        self.assertIs(mcp_server.generator_job(), job)
        job.add(0)  # no such process: nothing happens
        child = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(60)"], stdin=subprocess.DEVNULL,
                                 stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                                 creationflags=subprocess.CREATE_NO_WINDOW)
        self.addCleanup(child.kill)
        job.add(child.pid)
        self.assertTrue(job.kernel.CloseHandle(job.handle))  # what the end of the server does
        child.wait(timeout=20)  # the job ends its processes when its last handle closes
        self.assertIsNotNone(child.returncode)

    def test_a_job_is_continued_only_with_the_same_pages_and_without_output(self):
        job = mcp_server.create_job("Проба")
        work = job / "work"
        work.mkdir()
        page = "// @page id=01 format=A4\n// @block id=B01 role=setup task=1\n1\n// @endblock\n"
        (work / "page_01.txt").write_text(page, encoding="utf-8", newline="")  # the way generate_pages writes it
        (work / "request.json").write_text(json.dumps({
            "source_paths": [str(self.root / "moved-elsewhere" / "page_01.txt")],  # absolute paths break after a move
            "reference": {"kind": "public_hwr200", "name": "ref_hwr200"}}), encoding="utf-8")

        def continue_job(pages, reference=None):
            found, saved = mcp_server.continued_job(job.name, pages, reference)
            return found, saved["reference"]["name"]

        self.assertEqual(continue_job([page]), (job, "ref_hwr200"))
        self.assertEqual(continue_job([page], "ref_hwr200"), (job, "ref_hwr200"))
        mismatches = (
            ([page, page], "The job has 1 page\\(s\\), not 2"),
            ([], "The job has 1 page\\(s\\), not 0"),
            ([page.replace("task=1", "task=2")], "page_01.txt of the job differs from the page sent now"),
            ([page + "\n"], "page_01.txt of the job differs"),
        )
        for pages, message in mismatches:
            with self.subTest(message=message), self.assertRaisesRegex(mcp_server.Mismatch, message):
                continue_job(pages)
        with self.assertRaisesRegex(mcp_server.Mismatch, "made with reference 'ref_hwr200', not 'my_line'"):
            continue_job([page], "my_line")
        (job / "output").mkdir()
        with self.assertRaises(FileExistsError):
            continue_job([page])
        other = mcp_server.create_job("Другая")
        (other / "work").mkdir()
        with self.assertRaisesRegex(ValueError, "no work/request.json"):
            mcp_server.continued_job(other.name, [page], None)
        with self.assertRaisesRegex(ValueError, "Use a job_id returned by generate_pages"):
            mcp_server.continued_job("../" + job.name, [page], None)

    def test_queued_resume_uses_the_current_request_and_rechecks_sources(self):
        async def resume_twice(job, change_source):
            work = job / "work"
            first_acquired, second_waiting = asyncio.Event(), asyncio.Event()

            class ObservableLock(asyncio.Lock):
                async def acquire(self):
                    if self.locked():
                        second_waiting.set()
                    await super().acquire()
                    if not first_acquired.is_set():
                        # The second resume queues before the first can replace the request.
                        first_acquired.set()
                        await second_waiting.wait()
                    return True

            async def generator(command, log, timeout):
                if change_source:
                    (work / "page_01.txt").write_text(PAGE.replace("x^2=1", "x^2=4"), encoding="utf-8", newline="")
                (work / "layout-check.json").write_text(json.dumps(report(1)), encoding="utf-8")
                return 0

            with (patch.object(mcp_server, "GENERATION_LOCK", ObservableLock()),
                  patch.object(mcp_server, "generator_path", return_value=["generate"]),
                  patch.object(mcp_server, "run_generator", generator)):
                async with asyncio.timeout(10), asyncio.TaskGroup() as group:
                    first = group.create_task(mcp_server.generate_pages(
                        [PAGE], title="First resume", check_only=True, resume_job_id=job.name))
                    await first_acquired.wait()
                    second = group.create_task(mcp_server.generate_pages(
                        [PAGE], title="Second resume", check_only=True, resume_job_id=job.name))
            return first.result(), second.result()

        for change_source in (False, True):
            with self.subTest(change_source=change_source):
                job = mcp_server.create_job("Queued resume")
                work = job / "work"
                work.mkdir()
                (work / "page_01.txt").write_text(PAGE, encoding="utf-8", newline="")
                request = work / "request.json"
                # The first resume fills in the title omitted from the original request.
                request.write_text(json.dumps({"source_paths": ["page_01.txt"]}), encoding="utf-8")

                first, second = asyncio.run(resume_twice(job, change_source))
                self.assertEqual((first.isError, first.structuredContent["status"]), (False, "checked"))
                if change_source:
                    self.assertTrue(second.isError, second.structuredContent)
                    self.assertEqual(second.structuredContent["code"], "resume_mismatch")
                    self.assertIn("page_01.txt of the job differs", second.structuredContent["message"])
                    self.assertFalse((work / "request-2.json").exists())
                else:
                    self.assertEqual((second.isError, second.structuredContent["status"]), (False, "checked"))
                self.assertEqual(json.loads(request.read_text(encoding="utf-8"))["title"], "First resume")

    def test_resume_reports_busy_before_reading_a_missing_request(self):
        job = mcp_server.create_job("Busy resume")
        (job / "work").mkdir()

        async def resume():
            return await mcp_server.generate_pages([PAGE], resume_job_id=job.name)

        with (patch.object(mcp_server, "GENERATION_LOCK", asyncio.Lock()),
              patch.object(mcp_server, "generator_path", return_value=["generate"])):
            with mcp_server.take_generation_lock():
                busy = asyncio.run(resume())
            missing = asyncio.run(resume())

        self.assertEqual((busy.isError, busy.structuredContent["code"]), (True, "busy"))
        self.assertEqual((missing.isError, missing.structuredContent["code"]), (True, "job_error"))
        self.assertIn("no work/request.json", missing.structuredContent["message"])

    def test_inspect_image_names_the_pages_of_an_earlier_run(self):
        job = mcp_server.create_job("Проба")
        work = job / "work"
        work.mkdir()
        with self.assertRaisesRegex(ValueError, "review-sheet.png is not in work/: this job has no review sheet"):
            mcp_server.artifact_png(job.name, "review-sheet.png")
        with self.assertRaisesRegex(ValueError, "page1.png is not in output/.*no earlier pages are kept in this job"):
            mcp_server.artifact_png(job.name, "page1.png")
        (work / "attempt-1").mkdir()
        (work / "attempt-2").mkdir()
        (work / "attempt-2/page1.png").write_bytes(b"png")  # the latest attempt keeps the page
        self.assertEqual(mcp_server.artifact_png(job.name, "attempt-2/page1.png"), work / "attempt-2/page1.png")
        with self.assertRaisesRegex(ValueError, "previous pages are in work/attempt-2/: open attempt-2/page1.png"):
            mcp_server.artifact_png(job.name, "page1.png")
        (work / "attempt-3").mkdir()  # a run that failed before it rendered anything
        with self.assertRaisesRegex(ValueError, "previous pages are in work/attempt-2/: open attempt-2/page1.png"):
            mcp_server.artifact_png(job.name, "page1.png")
        with self.assertRaisesRegex(ValueError, "review-sheet.png is not in work/: the pages are being drawn again"):
            mcp_server.artifact_png(job.name, "review-sheet.png")
        with self.assertRaisesRegex(ValueError, "attempt-9/page1.png is not in that job. Kept earlier pages: "
                                                "attempt-1/, attempt-2/, attempt-3/"):
            mcp_server.artifact_png(job.name, "attempt-9/page1.png")
        (work / "attempt-1/review-sheet.png").write_bytes(b"png")
        self.assertEqual(mcp_server.artifact_png(job.name, "attempt-1/review-sheet.png"),
                         work / "attempt-1/review-sheet.png")


# Launch the actual server in a separate process with a temporary checkout and
# substitute only the generator. The transport and tool registration are real.
# What the stand-in does depends on the title of the job, which it reads from work/request.json:
#   Долго          a first run times out; a continued job finishes
#   Не помещается   a first run fails because the pages do not fit; a continued job finishes
#   Сбой           a redraw fails in the strokes stage, before work/rejected.json is applied
#   Сбой масштаба  a redraw at the scale of the earlier pages does not fit; laid out anew it does
#   Замечание      the fragment drawn again is still flagged in the new report
#   Кэш            the strokes cache was rebuilt: every fragment is drawn anew
#   Нет в кэше     only the requested fragment is not in the cache yet
#   Много          every page has three rows with the formula
#   Старый отчёт   a report without quality.unchecked_symbols
STDIO_FIXTURE = r"""
import json
import os
from pathlib import Path
import sys

sys.path.insert(0, sys.argv[1])
from PIL import Image
import mcp_server as server

server.ROOT = Path(sys.argv[2]).resolve()
server.generator_path = lambda: [sys.executable, '-X', 'utf8', 'generate.py']

# What the report says about the fragments of PAGE: the task number, then a text and a formula.
FORMULA = {'kind': 'math', 'text': 'x^2=1.', 'variant': 0, 'box_mm': [56.0, 10.4, 71.4, 15.4]}
ROWS = [
    [{'kind': 'math', 'text': '1', 'variant': 0, 'box_mm': [9.9, 6.0, 11.6, 9.7]}],
    [{'kind': 'text', 'text': 'Условие', 'variant': 0, 'box_mm': [8.3, 10.2, 50.0, 20.8]}, FORMULA],
]
CACHE = {'fingerprint': 'test', 'items': {'math': {'1': [{}], 'x^2=1.': [{}]}, 'text': {'Условие': [{}]}}}
SCALE = {'first': (0.97, 0.88), 'again': (0.92, 0.8)}
TRACEBACK = 'Traceback (most recent call last):\n  File "tools/scrawler/ink.py", line 1, in <module>\n'

async def generator(command, log, timeout):
    work = log.parent
    job = work.parent
    request = json.loads((work / 'request.json').read_text(encoding='utf-8'))
    title = request['title']
    sources = sorted(work.glob('page_*.txt'))
    assert sources[0].read_text(encoding='utf-8').startswith('// @page')
    assert (work / 'reference/sample.txt').read_text(encoding='utf-8') == 'Пробная строка'
    assert command[:5] == [sys.executable, '-X', 'utf8', 'generate.py', '--input']
    assert [Path(path) for path in command[5:command.index('--seed')]] == sources
    options = dict(zip(command[command.index('--seed')::2], command[command.index('--seed') + 1::2]))
    margin = float(options.pop('--margin-mm'))
    assert margin == 6 and 5 <= margin <= 15, options
    assert ('--size-factor' in options) == ('--density' in options), options
    pinned = (float(options.pop('--size-factor')), float(options.pop('--density'))) if '--size-factor' in options else None
    assert ('--server-pid' in options) == (sys.platform != 'win32'), options  # the worker ends with the server
    if sys.platform != 'win32':
        assert int(options.pop('--server-pid')) == os.getpid(), options
    check_seeds = int(options.pop('--check-seeds'))
    assert options.pop('--seed') == str(request['seed']), options
    assert options == {'--reference': str(work / 'reference/sample.npy'),
                       '--reference-text': str(work / 'reference/sample.txt')}, options
    again = log.name.startswith('redraw-')
    if again:
        assert check_seeds == json.loads(log.with_suffix('.json').read_text(encoding='utf-8'))['check_seeds']
    else:
        assert check_seeds == request['check_seeds'], (check_seeds, request)

    log.write_text('Symbols the classifier does not check: α β\n', encoding='utf-8')
    (work / 'ink-cache.json').write_text(json.dumps(CACHE), encoding='utf-8')
    if timeout == 1 or title == 'Долго' and not request.get('resumed'):
        raise TimeoutError  # before the request is applied, as when the model is still writing
    if title == 'Не помещается' and not request.get('resumed') or again and pinned and title == 'Сбой масштаба':
        log.write_text(TRACEBACK + 'layout.FitError: Cannot fit the requested A4 pages. Page 1: Too wide at this size: '
                                   'x^2=1.\nERROR: Layout or export failed (1).\n', encoding='utf-8')
        return 1
    if again:
        # The previous pages, their report, review sheets and strokes cache are archived, and the run is noted.
        assert not (job / 'output').exists() and not (work / 'review-sheet.png').exists(), 'output or sheets left behind'
        assert log.with_suffix('.json').is_file(), 'the run is not noted'
        attempts = sorted(work.glob('attempt-*'))
        assert attempts and all((attempts[-1] / name).is_file()
                                for name in ('ink-cache.json', 'layout-report.json', 'review-sheet.png')), attempts
        rejected = work / 'rejected.json'
        if rejected.is_file():  # the first run of this call; a second one finds its request applied
            entries = json.loads(rejected.read_text(encoding='utf-8'))
            assert [{key: entry[key] for key in ('kind', 'text', 'variant')} for entry in entries] == [
                {'kind': 'math', 'text': 'x^2=1.', 'variant': 0}], entries
            if title == 'Сбой':  # the strokes stage stops before the request is applied
                log.write_text(TRACEBACK + "ValueError: Unsupported handwriting characters in 'x^2=1.': {'☾'}\n"
                                           'ERROR: Handwriting generation failed (1).\n', encoding='utf-8')
                return 1
            rejected.replace(work / 'rejected-applied-0123abcd.json')
            with log.open('a', encoding='utf-8') as stream:
                if title == 'Кэш':  # the code changed: the cache is new and every page is written again
                    stream.write("Drawn anew anyway (cache rebuilt): math 'x^2=1.'\n")
                elif title == 'Нет в кэше':  # only this fragment was missing: that says nothing about the other pages
                    stream.write("Drawn anew anyway (not in the cache yet): math 'x^2=1.'\n")

    if '--check-only' in command:
        report_name = 'layout-check.json'
    else:
        report_name = 'layout-report.json'
        output = job / 'output'
        output.mkdir()
        (output / 'pages.pdf').write_bytes(b'%PDF')
        for i in range(1, len(sources) + 1):
            (output / f'page{i}.pdf').write_bytes(b'%PDF')
            (output / f'page{i}.svg').write_text('<svg/>', encoding='utf-8')
            Image.new('RGB', (2480, 3508), 'white').save(output / f'page{i}.png')
        Image.new('RGB', (800, 2200), 'white').save(work / 'review-sheet.png')
    size, density = pinned or (SCALE['again'] if again else SCALE['first'])
    flagged = [] if again or title == 'Чисто' else [dict(FORMULA, page=1, notes={'weak': ['2']})]
    if again and title == 'Замечание':  # the fragment drawn again is still doubtful
        flagged = [dict(FORMULA, page=1, notes={'forced': ['2']})]
    quality = {'summary': {kind: 1 for entry in flagged for kind in entry['notes']}, 'flagged': flagged}
    if title != 'Старый отчёт':
        quality['unchecked_symbols'] = ['α']  # what a current export.py writes into the report
    rows = [ROWS[1] for _ in range(3)] if title == 'Много' else ROWS
    report = {'pages': [{'rows': [{'polygons': [[[0, 0], [1, 0], [1, 1]]], 'pieces': pieces} for pieces in rows]}
                        for _ in sources],
              'quality': quality, 'recognition_warnings': [], 'size_factor': size, 'density': density}
    (work / report_name).write_text(json.dumps(report), encoding='utf-8')
    return 0

server.run_generator = generator
server.server.run(transport='stdio')
"""

# A stand-in for the server. It starts a chain of two sleeping processes through run_generator, prints what the
# chain says about itself and waits to be ended.
SERVER_STAND_IN = r"""
import asyncio
import os
from pathlib import Path
import sys
sys.path.insert(0, sys.argv[1])
import mcp_server as server

async def main():
    log = Path(sys.argv[2]) / 'chain.log'
    run = asyncio.create_task(server.run_generator(
        [sys.executable, '-X', 'utf8', '-B', '-c', sys.argv[3], sys.argv[1], sys.argv[4], str(os.getpid())],
        log, 600))
    for _ in range(600):  # up to a minute until the chain says who it is
        if log.is_file() and log.read_text(encoding='utf-8').strip():
            break
        await asyncio.sleep(0.1)
    print(log.read_text(encoding='utf-8').strip() if log.is_file() else '', flush=True)
    await run

asyncio.run(main())
"""

# The generator stand-in and its child, each started with the folder of the tools as its first argument. On POSIX
# the child watches its launcher and the server, whose PID is its second argument, as ink_worker does; on Windows
# nothing in the chain watches anything: only the job object of the server can end it.
SLEEPING_CHAIN = r"""
import subprocess, sys
child = subprocess.Popen([sys.executable, '-X', 'utf8', '-B', '-c', sys.argv[2], sys.argv[1], sys.argv[3]],
                         stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True)
print(child.stdout.readline().strip(), flush=True)
child.wait()
"""
SLEEPING_WORKER = r"""
import os, sys, time
if sys.platform != 'win32':
    sys.path.insert(0, sys.argv[1])
    import ink_worker
    ink_worker.stop_with_launcher(os.getppid(), int(sys.argv[2]))
print(os.getppid(), os.getpid(), flush=True)
time.sleep(120)
"""


class StdioTest(unittest.IsolatedAsyncioTestCase):
    async def test_generator_timeout_terminates_process_tree(self):
        child_code = ("import subprocess, sys, time; "
                      "child = subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(30)']); "
                      "print(child.pid, flush=True); time.sleep(30)")
        with TemporaryDirectory() as temporary:
            log = Path(temporary) / "generation.log"
            with self.assertRaises(TimeoutError):
                await mcp_server.run_generator([sys.executable, "-c", child_code], log, 2)
            child_pid = int(log.read_text(encoding="utf-8").strip())
            self.assertFalse(await running(child_pid))

    async def test_generator_children_get_utf8_and_the_recorded_path(self):
        with TemporaryDirectory() as temporary:
            folder = Path(temporary).resolve()
            program = folder / "tools" / ("node.exe" if os.name == "nt" else "node")
            program.parent.mkdir()
            program.touch()
            program.chmod(0o755)
            (folder / "record.json").write_text(json.dumps({"tools": {"node": str(program)}}), encoding="utf-8")
            log = folder / "generation.log"
            code = "import os; print(os.environ['PYTHONUTF8']); print(os.environ['PATH'].split(os.pathsep)[0])"
            with patch.object(runtime, "INSTALL_RECORD", folder / "record.json"):
                self.assertEqual(await mcp_server.run_generator([sys.executable, "-c", code], log, 60), 0)
            utf8, first = log.read_text(encoding="utf-8").splitlines()
            self.assertEqual((utf8, first), ("1", str(program.parent)))

    async def test_the_generator_and_its_children_end_with_the_server(self):
        """The server stand-in is ended alone; its generator and the child of the generator must go with it."""
        with TemporaryDirectory() as temporary:
            helper = await asyncio.create_subprocess_exec(
                sys.executable, "-X", "utf8", "-B", "-c", SERVER_STAND_IN, str(Path(__file__).resolve().parent),
                temporary, SLEEPING_CHAIN, SLEEPING_WORKER,
                stdin=subprocess.DEVNULL, stdout=asyncio.subprocess.PIPE, stderr=subprocess.DEVNULL)
            pids = []
            try:
                line = await asyncio.wait_for(helper.stdout.readline(), 90)
                pids = [int(value) for value in line.split()]
                self.assertEqual(len(pids), 2, line)  # the generator and its child said who they are
                self.assertNotIn(helper.pid, pids)
                if sys.platform == "win32":  # without /T: the children are left to the job object of the server
                    taskkill = Path(os.environ["SystemRoot"]) / "System32/taskkill.exe"
                    subprocess.run([str(taskkill), "/F", "/PID", str(helper.pid)], stdout=subprocess.DEVNULL,
                                   stderr=subprocess.DEVNULL, timeout=30, creationflags=subprocess.CREATE_NO_WINDOW)
                else:
                    os.kill(helper.pid, signal.SIGKILL)
                await asyncio.wait_for(helper.wait(), 30)
                for pid in pids:
                    self.assertFalse(await running(pid), f"process {pid} outlived the server")
            finally:
                if helper.returncode is None:
                    await end(helper.pid)
                    await asyncio.wait_for(helper.wait(), 30)
                await end(*pids)

    async def test_stdio_handshake_validation_generation_and_image(self):
        with TemporaryDirectory() as temporary:
            async with stdio_client(checkout(temporary)) as (read, write):
                async with ClientSession(read, write, read_timeout_seconds=timedelta(seconds=30)) as client:
                    startup = await client.initialize()
                    self.assertIn("preserve its content, order and notation", startup.instructions)
                    self.assertIn("resume_job_id", startup.instructions)
                    self.assertIn("attempt-N/page1.png", startup.instructions)
                    listing = await client.list_tools()
                    self.assertEqual({item.name for item in listing.tools}, TOOLS)
                    schemas = {tool.name: tool.inputSchema["properties"] for tool in listing.tools}
                    self.assertIn("resume_job_id", schemas["generate_pages"])
                    self.assertIn("check_seeds", schemas["redraw_fragments"])
                    valid = await client.call_tool("validate_pages", {"pages": [PAGE]})
                    self.assertEqual(valid.structuredContent, {"valid": True, "page_count": 1, "errors": []})

                    rejected = await client.call_tool("generate_pages", {"pages": ["Plain text"]})
                    self.assertTrue(rejected.isError)
                    self.assertEqual(rejected.structuredContent["code"], "invalid_source")
                    checked = await client.call_tool("generate_pages", {"pages": [PAGE], "check_only": True})
                    self.assertFalse(checked.isError, checked)
                    self.assertEqual(checked.structuredContent["status"], "checked")
                    self.assertFalse(checked.structuredContent["resumed"])
                    self.assertTrue(checked.structuredContent["report_path"].endswith("layout-check.json"))

                    generated = await client.call_tool("generate_pages", {"pages": [PAGE], "title": "Проба"})
                    self.assertFalse(generated.isError, generated)
                    data = generated.structuredContent
                    self.assertEqual(data["status"], "generated")
                    self.assertEqual((data["visual_review"], data["resumed"], data["cache_rebuilt"]),
                                     ("pending", False, False))
                    self.assertEqual(data["reference"], {"kind": "public_hwr200", "name": "ref_hwr200"})
                    self.assertEqual(data["report"]["quality"]["summary"], {"weak": 1})
                    self.assertEqual(data["unchecked_symbols"], ["α"])  # from the report, which knows more than the log
                    self.assertNotIn("polygons", data["report"]["pages"][0]["rows"][0])
                    self.assertTrue(data["review_sheets"][0].endswith("review-sheet.png"))
                    self.assertNotEqual(data["job_id"], checked.structuredContent["job_id"])
                    self.assertTrue(Path(data["pages_pdf"]).is_file())

                    image = await client.call_tool("inspect_image", {"job_id": data["job_id"],
                                                   "filename": "page1.png", "box": [0, 0, 400, 200]})
                    self.assertFalse(image.isError, image)
                    content = image.content[1]
                    self.assertIsInstance(content, ImageContent)
                    self.assertEqual(content.mimeType, "image/png")
                    with Image.open(io.BytesIO(base64.b64decode(content.data))) as rendered:
                        self.assertEqual(rendered.size, (400, 200))

                    older = await client.call_tool("generate_pages", {"pages": [PAGE], "title": "Старый отчёт"})
                    self.assertEqual(older.structuredContent["unchecked_symbols"], ["α", "β"])  # from the log

                    timeout = await client.call_tool("generate_pages", {"pages": [PAGE], "timeout_seconds": 1})
                    self.assertTrue(timeout.isError)
                    self.assertEqual(timeout.structuredContent["code"], "timeout")
                    self.assertIn("timeout_seconds", timeout.structuredContent["advice"])
                    self.assertTrue(Path(timeout.structuredContent["log_path"]).is_file())

    async def test_fragments_are_drawn_again_in_the_same_job(self):
        with TemporaryDirectory() as temporary:
            async with stdio_client(checkout(temporary)) as (read, write):
                async with ClientSession(read, write, read_timeout_seconds=timedelta(seconds=30)) as client:
                    await client.initialize()

                    def work_of(made):
                        return Path(made.structuredContent["job_dir"]) / "work"

                    generated = await client.call_tool("generate_pages", {"pages": [PAGE], "title": "Проба"})
                    job_id = generated.structuredContent["job_id"]
                    work = work_of(generated)
                    request = (work / "request.json").read_bytes()

                    # A request that names nothing changes nothing.
                    missing = await client.call_tool("redraw_fragments", {"job_id": job_id, "fragments": [{"page": 1, "text": "нет"}]})
                    self.assertTrue(missing.isError, missing)
                    self.assertEqual(missing.structuredContent["code"], "invalid_fragments")
                    self.assertIn("row 1: x^2=1.", missing.structuredContent["message"])
                    unknown = await client.call_tool("redraw_fragments", {
                        "job_id": "2026-12-19_mcp_none_000000000000", "fragments": [{"page": 1, "row": 0}]})
                    self.assertEqual(unknown.structuredContent["code"], "job_error")
                    self.assertTrue((work.parent / "output/page1.png").is_file())
                    self.assertFalse((work / "attempt-1").exists())

                    drawn = await client.call_tool("redraw_fragments", {"job_id": job_id, "fragments": [FORMULA]})
                    self.assertFalse(drawn.isError, drawn)
                    again = drawn.structuredContent
                    self.assertEqual(json.loads(drawn.content[0].text), again)
                    self.assertEqual((again["status"], again["job_id"], again["visual_review"]),
                                     ("generated", job_id, "pending"))
                    place = [56.0, 10.4, 71.4, 15.4]
                    self.assertEqual(again["redrawn"], [{"kind": "math", "text": "x^2=1.", "variant": 0, "box_mm": place,
                                                         "row": 1, "page": 1,
                                                         "now": {"row": 1, "box_mm": place, "notes": {}}}])
                    self.assertEqual((again["also_changed_pages"], again["replaced_request"]), ([], []))
                    # The pages keep the scale of the earlier report, and the answer stays within its limits.
                    self.assertEqual((again["scale_changed"], again["size_factor_before"], again["size_factor_after"],
                                      again["density_before"], again["density_after"], again["check_seeds"]),
                                     (False, 0.97, 0.97, 0.88, 0.88, 0))
                    self.assertNotIn("scale_released", again)
                    self.assertEqual((again["pages_omitted"], again["crops_omitted"], again["cache_rebuilt"]), (0, 0, False))
                    command = json.loads((work / "redraw-1.json").read_text(encoding="utf-8"))["command"]
                    at = command.index("--size-factor")
                    self.assertEqual(command[at:at + 4], ["--size-factor", "0.97", "--density", "0.88"])
                    self.assertEqual(again["report"]["quality"]["summary"], {})  # the new report of the run
                    self.assertNotIn("polygons", again["report"]["pages"][0]["rows"][0])
                    self.assertIn("polygons", json.loads((work / "layout-report.json").read_text(encoding="utf-8"))
                                  ["pages"][0]["rows"][0])  # the file is complete
                    self.assertTrue(again["log_path"].endswith("redraw-1.log"))
                    previous = Path(again["previous_output"])
                    self.assertEqual(previous, work / "attempt-1")
                    for name in ("page1.png", "pages.pdf", "layout-report.json", "review-sheet.png", "ink-cache.json"):
                        self.assertTrue((previous / name).is_file(), name)
                    self.assertEqual(json.loads((previous / "layout-report.json").read_text(encoding="utf-8"))
                                     ["quality"]["summary"], {"weak": 1})  # the report of the previous pages
                    self.assertFalse((work / "rejected.json").exists())
                    self.assertTrue((work / "rejected-applied-0123abcd.json").is_file())
                    self.assertEqual((work / "request.json").read_bytes(), request)  # the original request stays
                    self.assertEqual([item.type for item in drawn.content], ["text", "text", "image", "text", "image"])
                    self.assertEqual(drawn.content[1].text, "page1.png")
                    with picture(drawn, 2) as page:
                        width = page.size[0]
                        self.assertEqual(page.size[1], 2000)  # the whole page, shrunk from 3508 pixels
                    self.assertIn("row 1 drawn again", drawn.content[3].text)
                    with picture(drawn, 4) as crop:  # the row with the formula, enlarged
                        self.assertGreater(crop.size[0], 277)
                        self.assertLess(crop.size[0], width)

                    # A pixel box names the same fragment; each run keeps the pages it replaces.
                    boxed = await client.call_tool("redraw_fragments", {
                        "job_id": job_id, "fragments": [{"page": 1, "box": [700, 100, 900, 200]}]})
                    self.assertFalse(boxed.isError, boxed)
                    self.assertEqual(Path(boxed.structuredContent["previous_output"]), work / "attempt-2")

                    # A failing run leaves the previous pages in the attempt folder and says so, with the cause.
                    broken = await client.call_tool("generate_pages", {"pages": [PAGE], "title": "Сбой"})
                    failed_job = Path(broken.structuredContent["job_dir"])
                    failed = await client.call_tool("redraw_fragments", {
                        "job_id": broken.structuredContent["job_id"], "fragments": [FORMULA]})
                    self.assertTrue(failed.isError, failed)
                    self.assertEqual((failed.structuredContent["code"], failed.structuredContent["exit_code"]),
                                     ("generation_failed", 1))
                    self.assertEqual(failed.structuredContent["reason"],
                                     "Unsupported handwriting characters in 'x^2=1.': {'☾'}")
                    self.assertEqual(failed.structuredContent["advice"], "Replace the characters the reason lists.")
                    self.assertEqual(Path(failed.structuredContent["previous_output"]), failed_job / "work/attempt-1")
                    self.assertTrue((failed_job / "work/attempt-1/pages.pdf").is_file())
                    self.assertFalse((failed_job / "output").exists())
                    self.assertTrue((failed_job / "work/rejected.json").is_file())  # the strokes stage never applied it
                    self.assertIn("The previous pages are in previous_output", failed.structuredContent["message"])

                    # Only a job with exported pages can be drawn again.
                    checked = await client.call_tool("generate_pages", {"pages": [PAGE], "check_only": True})
                    nothing = await client.call_tool("redraw_fragments", {
                        "job_id": checked.structuredContent["job_id"], "fragments": [{"page": 1, "row": 1}]})
                    self.assertEqual(nothing.structuredContent["code"], "job_error")
                    self.assertIn("only checked for layout", nothing.structuredContent["message"])

                    # After a timeout the pages are archived and the request is still unapplied;
                    # the next call goes on without an output folder and replaces the request.
                    late = await client.call_tool("redraw_fragments", {"job_id": job_id, "fragments": [FORMULA],
                                                                        "timeout_seconds": 1})
                    self.assertEqual(late.structuredContent["code"], "timeout")
                    self.assertIn("A new call draws the fragments again", late.structuredContent["message"])
                    self.assertEqual(Path(late.structuredContent["previous_output"]), work / "attempt-3")
                    self.assertFalse((work.parent / "output").exists())
                    self.assertTrue((work / "rejected.json").is_file())
                    retried = await client.call_tool("redraw_fragments", {"job_id": job_id, "fragments": [FORMULA]})
                    self.assertFalse(retried.isError, retried)
                    self.assertEqual(retried.structuredContent["status"], "generated")
                    self.assertIsNone(retried.structuredContent["previous_output"])
                    # The replaced request is the one the timed-out call wrote, for the same fragment.
                    [replaced] = retried.structuredContent["replaced_request"]
                    self.assertEqual({key: replaced[key] for key in ("kind", "text", "variant", "note")},
                                     {"kind": "math", "text": "x^2=1.", "variant": 0, "note": "redraw 3, page 1"})
                    self.assertTrue(retried.structuredContent["log_path"].endswith("redraw-4.log"))
                    self.assertTrue((work.parent / "output/page1.png").is_file())

    async def test_a_redraw_keeps_the_scale_or_lays_out_the_pages_anew(self):
        with TemporaryDirectory() as temporary:
            async with stdio_client(checkout(temporary)) as (read, write):
                async with ClientSession(read, write, read_timeout_seconds=timedelta(seconds=30)) as client:
                    await client.initialize()

                    def make(title, **options):
                        return client.call_tool("generate_pages", {"pages": [PAGE], "title": title, **options})

                    def draw(made, **options):
                        return client.call_tool("redraw_fragments", {"job_id": made.structuredContent["job_id"],
                                                                     "fragments": [FORMULA], **options})

                    # The fragment drawn again does not fit at the old scale: a second run lays out the pages anew.
                    loose = await make("Сбой масштаба")
                    work = Path(loose.structuredContent["job_dir"]) / "work"
                    drawn = await draw(loose, check_seeds=3)  # the check of other seeds does not stand in the way
                    self.assertFalse(drawn.isError, drawn)
                    again = drawn.structuredContent
                    self.assertEqual((again["scale_changed"], again["scale_released"]), (True, True))
                    self.assertEqual((again["size_factor_before"], again["size_factor_after"],
                                      again["density_before"], again["density_after"]), (0.97, 0.92, 0.88, 0.8))
                    self.assertEqual((again["check_seeds"], again["also_changed_pages"]), (3, []))
                    self.assertTrue(again["log_path"].endswith("redraw-2.log"))
                    first = json.loads((work / "redraw-1.json").read_text(encoding="utf-8"))
                    second = json.loads((work / "redraw-2.json").read_text(encoding="utf-8"))
                    command = first["command"]
                    at = command.index("--size-factor")
                    self.assertEqual(command[at:at + 4], ["--size-factor", "0.97", "--density", "0.88"])
                    self.assertEqual(command[command.index("--check-seeds") + 1], "3")
                    self.assertNotIn("--size-factor", second["command"])
                    self.assertTrue(second["scale_released"])
                    self.assertEqual([path.name for path in sorted(work.glob("attempt-*"))], ["attempt-1"])
                    self.assertFalse((work / "rejected.json").exists())  # the first run applied it in the strokes stage
                    self.assertTrue((work / "rejected-applied-0123abcd.json").is_file())
                    self.assertEqual([item.type for item in drawn.content], ["text", "text", "image", "text", "image"])

                    # A strokes cache that is not JSON is named, with the way out.
                    (work / "ink-cache.json").write_text("{not json", encoding="utf-8")
                    broken = await draw(loose)
                    self.assertEqual(broken.structuredContent["code"], "job_error")
                    self.assertIn("work/ink-cache.json is damaged: not valid JSON", broken.structuredContent["message"])
                    self.assertEqual(broken.structuredContent["advice"], mcp_server.DAMAGED_CACHE)

                    # The fragment drawn again is still doubtful: now says where it is and what is noted about it.
                    doubtful = await make("Замечание")
                    drawn = await draw(doubtful)
                    self.assertFalse(drawn.isError, drawn)
                    again = drawn.structuredContent
                    place = [56.0, 10.4, 71.4, 15.4]
                    self.assertEqual(again["redrawn"][0]["now"], {"row": 1, "box_mm": place, "notes": {"forced": ["2"]}})
                    self.assertEqual(again["report"]["quality"]["flagged"][0]["notes"], {"forced": ["2"]})
                    self.assertEqual(again["report"]["quality"]["summary"], {"forced": 1})

                    # After a change of the code the cache is new and everything was drawn again; a fragment that
                    # is merely not in the cache yet says nothing about the other pages.
                    for title, rebuilt in (("Кэш", True), ("Нет в кэше", False)):
                        made = await make(title)
                        drawn = await draw(made)
                        self.assertFalse(drawn.isError, drawn)
                        self.assertEqual(drawn.structuredContent["cache_rebuilt"], rebuilt, title)

    async def test_the_answer_of_a_redraw_shows_at_most_four_pages_and_eight_crops(self):
        with TemporaryDirectory() as temporary:
            async with stdio_client(checkout(temporary)) as (read, write):
                async with ClientSession(read, write, read_timeout_seconds=timedelta(seconds=60)) as client:
                    await client.initialize()
                    made = await client.call_tool("generate_pages", {"pages": [PAGE] * 5, "title": "Много"})
                    self.assertFalse(made.isError, made)
                    drawn = await client.call_tool("redraw_fragments", {"job_id": made.structuredContent["job_id"],
                                                                        "fragments": [FORMULA]})
                    self.assertFalse(drawn.isError, drawn)
                    again = drawn.structuredContent
                    # The same strokes stand on every page: all five changed, the named one comes first.
                    self.assertEqual((again["also_changed_pages"], again["pages_omitted"], again["crops_omitted"]),
                                     ([2, 3, 4, 5], 1, 7))
                    self.assertEqual(json.loads(drawn.content[0].text), again)
                    texts = [item.text for item in drawn.content if item.type == "text"]
                    self.assertEqual(texts[1:5], ["page1.png", "page2.png", "page3.png", "page4.png"])
                    self.assertEqual(texts[5:], ["page1.png · row 0 drawn again", "page1.png · row 1 drawn again",
                                                 "page1.png · row 2 drawn again", "page2.png · row 0 drawn again",
                                                 "page2.png · row 1 drawn again", "page2.png · row 2 drawn again",
                                                 "page3.png · row 0 drawn again", "page3.png · row 1 drawn again"])
                    self.assertEqual(sum(isinstance(item, ImageContent) for item in drawn.content), 12)
                    self.assertEqual([piece["page"] for piece in again["redrawn"]], [1])
                    self.assertEqual(len(made.structuredContent["page_files"]), 5)

    async def test_a_job_is_continued_with_resume_job_id(self):
        with TemporaryDirectory() as temporary:
            async with stdio_client(checkout(temporary)) as (read, write):
                async with ClientSession(read, write, read_timeout_seconds=timedelta(seconds=30)) as client:
                    await client.initialize()

                    def run(**arguments):
                        return client.call_tool("generate_pages", arguments)

                    def noted(made, name="request.json"):
                        return json.loads((Path(made.structuredContent["job_dir"]) / "work" / name)
                                          .read_text(encoding="utf-8"))

                    checked = await run(pages=[PAGE], check_only=True)
                    job_id = checked.structuredContent["job_id"]

                    # The pages and the reference must be those of the job.
                    other = await run(pages=[PAGE, PAGE], resume_job_id=job_id)
                    self.assertEqual((other.structuredContent["code"], other.structuredContent["job_id"]),
                                     ("resume_mismatch", job_id))
                    self.assertIn("The job has 1 page(s), not 2", other.structuredContent["message"])
                    other = await run(pages=[PAGE.replace("task=12", "task=13")], resume_job_id=job_id)
                    self.assertEqual(other.structuredContent["code"], "resume_mismatch")
                    self.assertIn("page_01.txt of the job differs", other.structuredContent["message"])
                    other = await run(pages=[PAGE], resume_job_id=job_id, reference_name="my_line")
                    self.assertEqual(other.structuredContent["code"], "resume_mismatch")
                    self.assertIn("made with reference 'ref_hwr200', not 'my_line'", other.structuredContent["message"])
                    unknown = await run(pages=[PAGE], resume_job_id="2026-12-19_mcp_none_000000000000")
                    self.assertEqual(unknown.structuredContent["code"], "job_error")

                    # The strokes of a layout check are kept: the export continues the same job.
                    work = Path(checked.structuredContent["job_dir"]) / "work"
                    kept = {name: (work / name).read_bytes() for name in
                            ("page_01.txt", "reference/sample.npy", "reference/sample.txt")}
                    continued = await run(pages=[PAGE], resume_job_id=job_id)
                    self.assertFalse(continued.isError, continued)
                    data = continued.structuredContent
                    self.assertEqual((data["status"], data["job_id"], data["resumed"]), ("generated", job_id, True))
                    self.assertTrue(data["source_paths"][0].startswith(data["job_dir"]))  # built from the job folder
                    self.assertEqual({name: (work / name).read_bytes() for name in kept}, kept)  # nothing rewritten
                    self.assertEqual((noted(continued, "request-1.json")["check_only"], noted(continued)["check_only"]),
                                     (True, False))
                    self.assertEqual((data["reference"]["name"], noted(continued)["title"]), ("ref_hwr200", "pages"))
                    self.assertEqual(Path(data["log_path"]).name, "generation.log")
                    self.assertTrue(Path(data["job_dir"], "work", "generation-1.log").is_file())

                    # A job whose pages exist is not continued again, and nothing of it is rewritten.
                    before = Path(data["job_dir"], "work", "request.json").read_bytes()
                    twice = await run(pages=[PAGE], resume_job_id=job_id)
                    self.assertEqual((twice.structuredContent["code"], twice.structuredContent["job_id"]),
                                     ("already_generated", job_id))
                    self.assertIn("redraw_fragments", twice.structuredContent["advice"])
                    self.assertEqual(Path(data["job_dir"], "work", "request.json").read_bytes(), before)

                    # After a timeout the job goes on with new parameters, without a second job folder.
                    late = await run(pages=[PAGE], title="Долго", timeout_seconds=1)
                    self.assertEqual((late.structuredContent["code"], late.structuredContent["resumed"]),
                                     ("timeout", False))
                    self.assertIn("resume_job_id", late.structuredContent["advice"])
                    continued = await run(pages=[PAGE], resume_job_id=late.structuredContent["job_id"],
                                          seed=7, check_seeds=2)
                    self.assertFalse(continued.isError, continued)
                    data = continued.structuredContent
                    self.assertEqual((data["status"], data["resumed"], data["job_id"]),
                                     ("generated", True, late.structuredContent["job_id"]))
                    request = noted(continued)
                    self.assertEqual((request["seed"], request["check_seeds"], request["title"]), (7, 2, "Долго"))
                    self.assertEqual(Path(data["job_dir"], "work", "generation-1.log").read_text(encoding="utf-8"),
                                     "Symbols the classifier does not check: α β\n")  # the log of the stopped run

                    # After a failure the answer names the cause and what to change; the same job continues.
                    failed = await run(pages=[PAGE], title="Не помещается")
                    self.assertEqual((failed.structuredContent["code"], failed.structuredContent["exit_code"]),
                                     ("generation_failed", 1))
                    self.assertTrue(failed.structuredContent["reason"].startswith(
                        "Cannot fit the requested A4 pages. Page 1: Too wide at this size"), failed.structuredContent)
                    self.assertIn("split the material over more pages", failed.structuredContent["advice"])
                    self.assertIn("Add a break with \\qquad", failed.structuredContent["advice"])
                    self.assertFalse(Path(failed.structuredContent["job_dir"], "output").exists())
                    continued = await run(pages=[PAGE], resume_job_id=failed.structuredContent["job_id"])
                    self.assertEqual((continued.structuredContent["status"], continued.structuredContent["resumed"]),
                                     ("generated", True))

    async def test_a_second_process_gets_busy_until_the_first_has_finished(self):
        with TemporaryDirectory() as temporary:
            async with stdio_client(checkout(temporary)) as (read, write):
                async with ClientSession(read, write, read_timeout_seconds=timedelta(seconds=30)) as client:
                    await client.initialize()
                    made = await client.call_tool("generate_pages", {"pages": [PAGE]})
                    # This process stands in for a second server: it holds the lock of the same checkout.
                    with patch.object(mcp_server, "generations_dir", lambda: Path(temporary) / "generations"):
                        held = mcp_server.take_generation_lock()
                        try:
                            busy = await client.call_tool("generate_pages", {"pages": [PAGE]})
                            drawing = await client.call_tool("redraw_fragments", {
                                "job_id": made.structuredContent["job_id"], "fragments": [{"page": 1, "row": 1}]})
                        finally:
                            held.close()
                    self.assertEqual((busy.isError, busy.structuredContent), (True, {
                        "status": "error", "code": "busy", "message": "Another Scrawler process is generating. "
                        "Call again when it has finished."}))
                    self.assertEqual((drawing.isError, drawing.structuredContent["code"]), (True, "busy"))
                    self.assertTrue((Path(made.structuredContent["output_dir"]) / "page1.png").is_file())
                    self.assertFalse((Path(made.structuredContent["job_dir"]) / "work" / "attempt-1").exists())
                    after = await client.call_tool("generate_pages", {"pages": [PAGE]})
                    self.assertEqual(after.structuredContent["status"], "generated")

    async def test_inspect_image_opens_the_pages_of_an_earlier_run(self):
        with TemporaryDirectory() as temporary:
            async with stdio_client(checkout(temporary)) as (read, write):
                async with ClientSession(read, write, read_timeout_seconds=timedelta(seconds=30)) as client:
                    await client.initialize()

                    def look(job_id, filename, **options):
                        return client.call_tool("inspect_image", {"job_id": job_id, "filename": filename, **options})

                    made = await client.call_tool("generate_pages", {"pages": [PAGE]})
                    job_id = made.structuredContent["job_id"]
                    sheet = await look(job_id, "review-sheet.png")
                    self.assertFalse(sheet.isError, sheet)
                    self.assertTrue(sheet.content[0].text.startswith("review-sheet.png · original 800 × 2200 px"))
                    drawn = await client.call_tool("redraw_fragments", {"job_id": job_id, "fragments": [FORMULA]})
                    self.assertFalse(drawn.isError, drawn)
                    # The pages of the run before are there under the name of their attempt.
                    kept = (("attempt-1/page1.png", "2480 × 3508"), ("attempt-1/review-sheet.png", "800 × 2200"))
                    for filename, size in kept:
                        earlier = await look(job_id, filename)
                        self.assertFalse(earlier.isError, earlier)
                        self.assertTrue(earlier.content[0].text.startswith(f"{filename} · original {size} px"))
                        self.assertIsInstance(earlier.content[1], ImageContent)
                    absent = await look(job_id, "attempt-5/page1.png")
                    self.assertTrue(absent.isError, absent)
                    self.assertIn("attempt-5/page1.png is not in that job. Kept earlier pages: attempt-1/",
                                  absent.content[0].text)
                    current = await look(job_id, "page1.png", box=[0, 0, 400, 200])
                    self.assertFalse(current.isError, current)
                    self.assertTrue(current.content[0].text.startswith("page1.png · original 2480 × 3508 px"))

                    # A redraw that failed left no output/: the answer says where the previous pages are and why.
                    broken = await client.call_tool("generate_pages", {"pages": [PAGE], "title": "Сбой"})
                    job_id = broken.structuredContent["job_id"]
                    failed = await client.call_tool("redraw_fragments", {"job_id": job_id, "fragments": [FORMULA]})
                    self.assertEqual(failed.structuredContent["code"], "generation_failed")
                    gone = await look(job_id, "page1.png")
                    self.assertTrue(gone.isError, gone)
                    self.assertEqual(gone.content[0].text, "Error executing tool inspect_image: page1.png is not in "
                                   "output/: the pages are being drawn again or a redraw was interrupted. The previous "
                                   "pages are in work/attempt-1/: open attempt-1/page1.png.")
                    kept = await look(job_id, "attempt-1/page1.png")
                    self.assertFalse(kept.isError, kept)
                    self.assertTrue(kept.content[0].text.startswith("attempt-1/page1.png · original 2480 × 3508 px"))


if __name__ == "__main__":
    unittest.main()
