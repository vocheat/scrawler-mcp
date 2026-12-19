# /// script
# requires-python = ">=3.12"
# dependencies = ["mcp==1.26.0", "Pillow==12.3.0"]
# ///
"""Local STDIO MCP entry point for the Scrawler A4 generator."""

import asyncio
from contextlib import asynccontextmanager, suppress
import ctypes
from ctypes import wintypes
from datetime import date
import io
import json
import os
from pathlib import Path
import re
import shutil
import signal
import subprocess
import sys
from typing import Annotated, TypedDict
from uuid import uuid4

from anyio import CancelScope
from mcp.server.fastmcp import FastMCP, Image
from mcp.types import CallToolResult, ImageContent, TextContent, ToolAnnotations
from PIL import Image as PillowImage
from pydantic import BaseModel, Field

from layout import PAGE_H, PAGE_W
from runtime import environment_python, search_path, tool_path
from source import parse_marked_page


ROOT = Path(__file__).resolve().parents[2]
MAX_PAGES = 30
MAX_FRAGMENTS = 40
MAX_REDRAWN = 12  # distinct fragments that one redraw_fragments call draws again at most
MAX_PAGE_IMAGES = 4  # whole pages that one redraw_fragments call returns at most
MAX_CROPS = 8  # enlarged crops of redrawn rows that one call returns at most
CROP_ZOOM = 2.5  # magnification of such a crop when max_side allows it
JOB_ID = re.compile(r"\d{4}-\d{2}-\d{2}_mcp_[\w-]{1,40}_[a-f0-9]{12}")
REFERENCE_NAME = re.compile(r"[\w-]{1,80}")
RESERVED_NAME = re.compile(r"CON|PRN|AUX|NUL|COM[1-9]|LPT[1-9]", re.IGNORECASE)  # never file names on Windows
PAGE_PNG = re.compile(r"page[1-9][0-9]*\.png")
REVIEW_PNG = re.compile(r"review-sheet(?:-([1-9][0-9]*))?\.png")
KEPT_PNG = re.compile(r"attempt-([1-9][0-9]*)/(page[1-9][0-9]*|review-sheet(?:-[1-9][0-9]*)?)\.png")
CONTROL = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\ud800-\udfff]")
ATTEMPT = re.compile(r"attempt-([1-9][0-9]*)")
REDRAW = re.compile(r"redraw-([1-9][0-9]*)\.json")
REQUEST = re.compile(r"request-([1-9][0-9]*)\.json")
PNG_SIZE = (round(PAGE_W / 25.4 * 300), round(PAGE_H / 25.4 * 300))  # every pageN.png, 300 dpi
CAUSE = re.compile(r"^(?:ERROR: |[\w.]*Error: )(.+)$")  # a "<Name>Error: …" or "ERROR: …" line of the log
FINAL = re.compile(r"(?:Handwriting generation|Layout or export) failed \(-?\d+\)\.$")  # what generate.py adds last
LAYOUT_FAILED = re.compile(r"ERROR: Layout or export failed \(-?\d+\)\.$")
LOG_WINDOW = 4 << 20  # bytes of the log that are read
LOG_HEAD = 1 << 16  # bytes of the start of a longer log, where ink.py says what it draws anew
REBUILT = "Drawn anew anyway (cache rebuilt)"  # ink.py: every rejected fragment is drawn because the cache is new
KILL_ON_JOB_CLOSE = 0x2000  # JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE
EXTENDED_LIMIT = 9  # JobObjectExtendedLimitInformation
SET_QUOTA, TERMINATE = 0x0100, 0x0001  # process rights that joining a job needs
BUSY = "Another Scrawler process is generating. Call again when it has finished."
ALREADY_GENERATED = "This job already has its pages. Use redraw_fragments to draw fragments of them again, " \
                    "or start a new job for other pages."
DAMAGED_CACHE = ("Move work/ink-cache.json away and continue the job with generate_pages and resume_job_id: "
                 "everything is drawn anew.")
RESUME_AFTER_TIMEOUT = ("Increase timeout_seconds (up to 3600) and the timeout of the client. The same job continues "
                        "with resume_job_id and the same pages; large jobs can be split into several.")
REDRAW_AFTER_TIMEOUT = "Increase timeout_seconds (up to 3600) and the timeout of the client. A new call draws the " \
                       "fragments again."
ADVICE = (  # what to change for a cause in the log, from section 7 of tools/scrawler/README.md
    ("Cannot fit the requested A4 pages",
     "The page is named in the reason: shorten its text, split the material over more pages, reduce the figure "
     "areas (width_pct, height_mm) or set margin_mm to 5; see section 7 of tools/scrawler/README.md."),
    ("Too wide at this size", "Add a break with \\qquad or \\quad before the named line, or shorten it."),
    ("Too wide alongside figure", "Add a break with \\qquad to the named formula or use a smaller width_pct."),
    ("Unsupported handwriting characters", "Replace the characters the reason lists."),
    ("Missing mathematical symbols", "Replace the symbols the reason lists."),
    ("Invalid formula", "Correct the LaTeX of the formulas the reason names."),  # one formula or all bad ones at once
    ("Geometry check failed for seed",
     "Use a smaller check_seeds or change the layout; resume_job_id continues this job with the strokes made so far."),
    ("ink-cache.json is damaged", DAMAGED_CACHE),  # not valid JSON, or of another version of Scrawler
)
GENERATION_LOCK = asyncio.Lock()

PageText = Annotated[str, Field(min_length=1, max_length=100_000)]
Pages = Annotated[list[PageText], Field(min_length=1, max_length=MAX_PAGES,
                                         description="One fully marked A4 TXT source per array item, in page order.")]


class ValidationResult(TypedDict):
    valid: bool
    page_count: int
    errors: list[str]


class Fragment(BaseModel):
    """One place on a rendered page whose strokes are to be drawn again."""

    page: Annotated[int, Field(strict=True, ge=1, description="Page number, starting at 1.")]
    text: Annotated[str | None, Field(min_length=1, description=(
        "Fragment text as reported in quality.flagged or pages[].rows[].pieces. Every fragment of this page with "
        "this text is drawn again. A part of a longer text is accepted only when it lies in exactly one distinct "
        "fragment text of the page."))] = None
    variant: Annotated[int | None, Field(strict=True, ge=0, description=(
        "Only the fragments drawn with this cached variant, as reported next to the text; it narrows text, row "
        "and box alike."))] = None
    row: Annotated[int | None, Field(strict=True, ge=0, description=(
        "Index of a row in pages[page - 1].rows: every fragment of that row is drawn again."))] = None
    box: Annotated[tuple[int, int, int, int] | None, Field(description=(
        "Pixel bounds [left, top, right, bottom] in the original page PNG, as for inspect_image: "
        "every fragment whose strokes meet the box is drawn again."))] = None


Fragments = Annotated[list[Fragment], Field(min_length=1, max_length=MAX_FRAGMENTS, description=(
    "Fragments to draw again. Each names a page and exactly one of text, row or box; at most 12 distinct fragments "
    "are drawn again per call."))]


INSTRUCTIONS = r"""
Scrawler renders supplied text into handwritten A4 pages. When the user supplies a solution,
preserve its content, order and notation. When asked to solve an exercise, solve and verify
it yourself before sending it to Scrawler. Include the requested steps and answers and write
complete LaTeX formulas between single $ delimiters. Use one string per page, starting
with // @page id=01 format=A4. Put all writing inside // @block id=B01
role=setup|calculation|generalization|continuation ... // @endblock, choosing one role.
For a numbered setup, include task=12 and put 12 on the first line of the block.
Use // @figure id=F01 anchor=B01 after=task_number side=right width_pct=33
height_mm=auto min_height_mm=40 as a single directive when a blank figure area is needed.
Write answers on a normal line without \boxed. Leave line placement to the generator.

Call validate_pages for source syntax diagnostics. Call generate_pages(check_only=true)
to check whether the supplied pages and successive seeds fit. A normal generate_pages
call returns the PDF, per-page paths, review sheet paths and automatic report. The default
style uses a prepared personal my_line pair when available or the public upstream HWR200
sample otherwise. Report which was used. Only use a custom sample with the writer's consent.
When generate_pages fails or times out, read reason and advice in the answer. After a
layout check, a failure or a timeout, continue the same job with resume_job_id and the same
pages: its strokes are kept, so the model does not write them again.

Open the review-sheet PNGs and then every page PNG with inspect_image, also as
attempt-N/page1.png or attempt-N/review-sheet.png for the pages of an earlier run. Use pixel
crops when a detail is too small to read. Compare text and formulas with the source, including
signs, limits, fractions, radicals, subscripts and superscripts. Read the quality summary and
recognition warnings. Say which images you actually inspected. The model can omit or alter
letters and make errors in formulas. When a fragment on a page is miswritten or unreadable,
call redraw_fragments with that job_id and the page and text of the fragment (or its row, or
the pixel box you looked at; at most 12 fragments per call). It keeps the current pages in
work/attempt-N and their scale, draws only those fragments again and returns the updated page
PNGs (at most 4 per call), enlarged crops and a new report; redrawn[].now tells where each
fragment is now and whether it is still flagged. Inspect them again. The MCP tools preserve
each job folder.
""".strip()

server = FastMCP("Scrawler", instructions=INSTRUCTIONS)


def source_name(index: int) -> str:
    return f"page_{index:02d}.txt"


def validate_sources(pages: list[str]) -> list[str]:
    if sum(map(len, pages)) > 250_000:
        return ["The combined source exceeds 250,000 characters."]
    errors = []
    for index, page in enumerate(pages, 1):
        name = source_name(index)
        try:
            if CONTROL.search(page):
                raise ValueError(f"{name}: source contains a control character or invalid Unicode")
            parse_marked_page(page, name)
        except (ValueError, RecursionError) as exc:
            errors.append(str(exc))
    return errors


@server.tool(annotations=ToolAnnotations(readOnlyHint=True))
def validate_pages(pages: Pages) -> ValidationResult:
    """Check marked source syntax and report errors with file names and line numbers."""
    errors = validate_sources(pages)
    return {"valid": not errors, "page_count": len(pages), "errors": errors}


def reference_files(name: str | None) -> tuple[str, Path, bytes]:
    references = ROOT / "references"
    if name is not None and (not REFERENCE_NAME.fullmatch(name) or RESERVED_NAME.fullmatch(name)):
        raise ValueError("reference_name must be a simple base name from references/ without an extension.")
    sample = name or "my_line"
    npy = references / f"{sample}.npy"
    txt = references / f"{sample}.txt"
    if name is not None or (npy.is_file() and txt.is_file()):
        if any(not path.is_file() or path.resolve().parent != references.resolve() for path in (npy, txt)):
            raise ValueError(f"Expected references/{sample}.npy and references/{sample}.txt under references/.")
        transcription = txt.read_bytes()
        if not transcription.decode("utf-8-sig").strip():
            raise ValueError(f"The UTF-8 transcription references/{sample}.txt is empty.")
        return ("personal" if name is None else "custom"), npy, transcription

    examples = ROOT / "model" / "examples"
    npy, metadata = examples / "ref_hwr200.npy", examples / "ref_hwr200.json"
    if not npy.is_file() or not metadata.is_file():
        raise ValueError("No complete references/my_line pair or upstream model/examples/ref_hwr200 sample was found.")
    document = json.loads(metadata.read_text(encoding="utf-8-sig"))
    text = document.get("text") if isinstance(document, dict) else None
    if not isinstance(text, str) or not text.strip():
        raise ValueError("The public HWR200 sample is missing its transcription.")
    return "public_hwr200", npy, text.encode("utf-8")


def generator_path() -> list[str]:
    """This interpreter running generate.py, after checking what the generator needs."""
    missing = []
    if not environment_python(ROOT / "model/.venv").is_file():
        missing.append("model/.venv")
    if tool_path("uv") is None:
        missing.append("uv")
    if missing:
        raise RuntimeError(f"Missing {', '.join(missing)}. Follow INSTALL.md to prepare the generator.")
    return [sys.executable, "-X", "utf8", str(Path(__file__).with_name("generate.py"))]


def generator_command(paths, work, seed, margin_mm, check_seeds, check_only=False, scale=None) -> list[str]:
    """The generator for sources of one job, with the reference copy in its work/reference.

    scale, the size factor and density of an earlier report, keeps the layout scale of that report.
    """
    reference = work / "reference"
    command = [*generator_path(), "--input", *map(str, paths), "--seed", str(seed), "--margin-mm", str(margin_mm),
               "--check-seeds", str(check_seeds),
               "--reference", str(reference / "sample.npy"), "--reference-text", str(reference / "sample.txt")]
    if scale is not None:
        command += ["--size-factor", str(scale[0]), "--density", str(scale[1])]
    if sys.platform != "win32":
        command += ["--server-pid", str(os.getpid())]  # the handwriting process ends together with this server
    if check_only:
        command.append("--check-only")
    return command


# The generator runs in its own process group, so that a timeout stops it together with the model and export.
PROCESS_OPTIONS = ({"creationflags": subprocess.CREATE_NO_WINDOW} if sys.platform == "win32"
                   else {"start_new_session": True})


def generations_dir() -> Path:
    directory = ROOT / "generations"
    if directory.resolve() != directory:
        raise ValueError("generations/ must be located directly inside the Scrawler checkout.")
    return directory


def create_job(title: str) -> Path:
    base = generations_dir()
    base.mkdir(exist_ok=True)
    label = re.sub(r"[^\w-]+", "_", title.strip()).strip("_-")[:40] or "pages"
    while True:
        job = base / f"{date.today().isoformat()}_mcp_{label}_{uuid4().hex[:12]}"
        try:
            job.mkdir()
            return job
        except FileExistsError:
            continue


def job_folder(job_id: str) -> Path:
    """The folder of a job that generate_pages created."""
    if not JOB_ID.fullmatch(job_id):
        raise ValueError("Use a job_id returned by generate_pages.")
    job = generations_dir() / job_id
    if job.resolve() != job or not job.is_dir():
        raise ValueError("The job was not found in generations/.")
    return job


def next_number(work: Path, *patterns) -> int:
    """One more than the highest N in the names of work/ that match a pattern, over all patterns."""
    numbers = [int(match[1]) for path in work.iterdir() for pattern in patterns
               for match in (pattern.fullmatch(path.name),) if match]
    return max(numbers, default=0) + 1


class Busy(Exception):
    """Another process holds the lock of generations/."""


def take_generation_lock():
    """-> the open lock file, which releases the lock when it is closed; Busy while another process holds it.

    One generator at a time per checkout, over all MCP server processes. The operating system
    releases the lock when the holder ends.
    """
    generations_dir().mkdir(exist_ok=True)
    lock = (generations_dir() / ".generation.lock").open("a+b")
    try:
        if os.name == "nt":
            import msvcrt

            lock.seek(0)
            msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
        else:
            import fcntl

            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except OSError as error:
        lock.close()
        raise Busy(BUSY) from error
    return lock


@asynccontextmanager
async def exclusive_generation():
    """The lock between processes, taken and returned in a thread so that the server goes on answering."""
    lock = await asyncio.to_thread(take_generation_lock)
    try:
        yield
    finally:
        with CancelScope(shield=True):
            await asyncio.to_thread(lock.close)


class _BasicLimit(ctypes.Structure):
    _fields_ = [("per_process_time", ctypes.c_longlong), ("per_job_time", ctypes.c_longlong),
                ("flags", wintypes.DWORD), ("minimum_working_set", ctypes.c_size_t),
                ("maximum_working_set", ctypes.c_size_t), ("active_processes", wintypes.DWORD),
                ("affinity", ctypes.c_size_t), ("priority", wintypes.DWORD), ("scheduling", wintypes.DWORD)]


class _IoCounters(ctypes.Structure):
    _fields_ = [(name, ctypes.c_ulonglong) for name in ("reads", "writes", "other", "read_bytes", "written_bytes",
                                                        "other_bytes")]


class _ExtendedLimit(ctypes.Structure):
    _fields_ = [("basic", _BasicLimit), ("io", _IoCounters), ("process_memory", ctypes.c_size_t),
                ("job_memory", ctypes.c_size_t), ("peak_process_memory", ctypes.c_size_t),
                ("peak_job_memory", ctypes.c_size_t)]


class WindowsJob:
    """A job object whose processes end when its last handle closes, that is, with this server."""

    def __init__(self):
        self.kernel = kernel = ctypes.WinDLL("kernel32", use_last_error=True)
        kernel.CreateJobObjectW.argtypes = (ctypes.c_void_p, wintypes.LPCWSTR)
        kernel.CreateJobObjectW.restype = wintypes.HANDLE
        kernel.SetInformationJobObject.argtypes = (wintypes.HANDLE, ctypes.c_int, ctypes.c_void_p, wintypes.DWORD)
        kernel.SetInformationJobObject.restype = wintypes.BOOL
        kernel.OpenProcess.argtypes = (wintypes.DWORD, wintypes.BOOL, wintypes.DWORD)
        kernel.OpenProcess.restype = wintypes.HANDLE
        kernel.AssignProcessToJobObject.argtypes = (wintypes.HANDLE, wintypes.HANDLE)
        kernel.AssignProcessToJobObject.restype = wintypes.BOOL
        kernel.CloseHandle.argtypes = (wintypes.HANDLE,)
        kernel.CloseHandle.restype = wintypes.BOOL
        limits = _ExtendedLimit()
        limits.basic.flags = KILL_ON_JOB_CLOSE
        self.handle = kernel.CreateJobObjectW(None, None)
        if not self.handle:
            raise ctypes.WinError(ctypes.get_last_error())
        if not kernel.SetInformationJobObject(self.handle, EXTENDED_LIMIT, ctypes.byref(limits), ctypes.sizeof(limits)):
            kernel.CloseHandle(self.handle)
            raise ctypes.WinError(ctypes.get_last_error())

    def add(self, pid: int) -> None:
        """Puts a new process into the job. Whatever fails is ignored."""
        try:
            process = self.kernel.OpenProcess(SET_QUOTA | TERMINATE, False, pid)
            if process:
                self.kernel.AssignProcessToJobObject(self.handle, process)
                self.kernel.CloseHandle(process)
        except (OSError, TypeError, ValueError):  # ctypes.ArgumentError is a TypeError
            pass


_job = []  # the Windows job object, made once: a WindowsJob, or None where it cannot be made


def generator_job():
    """The job object that ends the generator together with this server, or None.

    Windows only. Nothing changes when the job cannot be made or a process cannot join it.
    """
    if sys.platform == "win32" and not _job:
        try:
            _job.append(WindowsJob())
        except (OSError, AttributeError, TypeError, ValueError):
            _job.append(None)
    return _job[0] if _job else None


async def stop_generation(process: asyncio.subprocess.Process) -> None:
    with CancelScope(shield=True):
        if process.returncode is None:
            if sys.platform == "win32":
                taskkill = Path(os.environ.get("SystemRoot", r"C:\Windows")) / "System32/taskkill.exe"
                try:
                    await asyncio.to_thread(
                        subprocess.run, [str(taskkill), "/T", "/F", "/PID", str(process.pid)],
                        stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=10,
                        creationflags=subprocess.CREATE_NO_WINDOW,
                    )
                except (OSError, subprocess.TimeoutExpired):
                    pass
            else:
                # The generator leads its own process group (see PROCESS_OPTIONS).
                await asyncio.to_thread(kill_group, process.pid)
            if process.returncode is None:
                try:
                    process.kill()
                except ProcessLookupError:
                    pass
        await process.wait()


def kill_group(pid: int) -> None:
    try:
        os.killpg(pid, signal.SIGKILL)
    except OSError:
        pass


async def run_generator(command: list[str], log_path: Path, timeout: int) -> int:
    environment = dict(os.environ, PYTHONUTF8="1", PATH=search_path())
    with log_path.open("wb") as log:
        process = await asyncio.create_subprocess_exec(
            *command, cwd=ROOT, env=environment, stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT,
            **PROCESS_OPTIONS,
        )
        if (job := generator_job()) is not None:
            job.add(process.pid)
        try:
            return await asyncio.wait_for(process.wait(), timeout)
        except (TimeoutError, asyncio.CancelledError):
            await stop_generation(process)
            raise


async def run_or_timeout(command: list[str], log: Path, timeout: int, advice: str) -> tuple[int | None, dict]:
    """Runs the generator -> (exit code, {}), or (None, the fields of the answer to a run stopped at the timeout)."""
    try:
        return await run_generator(command, log, timeout), {}
    except TimeoutError:
        summary = log_summary(log, include_tail=True, failed=True)
        summary.update(status="error", code="timeout", message=f"Scrawler exceeded {timeout} seconds.", advice=advice)
        return None, summary


def advice_for(reason: str) -> str | None:
    """What to change for the causes a log names; None when none of them is known."""
    return " ".join(text for start, text in ADVICE if start in reason) or None


def log_summary(log_path: Path, *, include_tail: bool = False, failed: bool = False) -> dict:
    if not log_path.is_file():
        return {}
    with log_path.open("rb") as stream:
        head = stream.read(LOG_HEAD).decode("utf-8", errors="replace") if log_path.stat().st_size > LOG_WINDOW else ""
        stream.seek(max(0, log_path.stat().st_size - LOG_WINDOW))
        log = stream.read().decode("utf-8", errors="replace")
    lines = [re.sub(r"\x1b\[[0-?]*[ -/]*[@-~]", "", line).strip() for line in log.splitlines()]
    unchecked = next((line.split(":", 1)[1].split() for line in reversed(lines)
                      if line.startswith("Symbols the classifier does not check:")), [])
    summary = {"summary": next((line for line in reversed(lines) if line), ""), "unchecked_symbols": unchecked,
               # What ink.py says at the start: the cache is new, so every page is written again. The line about
               # a fragment that is merely not in the cache yet does not count.
               "cache_rebuilt": REBUILT in head or any(REBUILT in line for line in lines)}
    if failed:
        # The last "<Name>Error: …" or "ERROR: …" line before the final line of generate.py names the cause.
        causes = [match[1] for line in lines if (match := CAUSE.match(line)) and not FINAL.fullmatch(match[1])]
        if causes:
            summary.update(reason=causes[-1], advice=advice_for(causes[-1]))
    if include_tail:
        summary["log_tail"] = "\n".join(line for line in lines if line)[-4000:]
    return summary


def layout_failed_at_fixed_scale(log_path: Path) -> bool:
    """Whether the generator stopped because the pages no longer fit at the scale that was kept."""
    summary = log_summary(log_path, failed=True)
    return bool(LAYOUT_FAILED.fullmatch(summary.get("summary", ""))
                and summary.get("reason", "").startswith("Cannot fit the requested A4 pages"))


def result(data: dict, *, error: bool = False) -> CallToolResult:
    return CallToolResult(
        isError=error, structuredContent=data,
        content=[TextContent(type="text", text=json.dumps(data, ensure_ascii=False))],
    )


def without_polygons(report) -> dict:
    """A copy of the report for the answer; the stroke polygons of every row stay in the file."""
    return {**report, "pages": [{**page, "rows": [{key: value for key, value in row.items() if key != "polygons"}
                                                   for row in page.get("rows", [])]} for page in report["pages"]]}


def finish(job: Path, data: dict, count: int, check_only: bool) -> dict:
    """data completed with the report of the finished generator run and, once exported, the page files."""
    work, output = job / "work", job / "output"
    report_path = work / ("layout-check.json" if check_only else "layout-report.json")
    report = json.loads(report_path.read_text(encoding="utf-8"))
    if len(report["pages"]) != count:
        raise ValueError(f"Expected {count} pages in {report_path.name}.")
    quality = report.get("quality") if isinstance(report.get("quality"), dict) else {}
    unchecked = quality.get("unchecked_symbols")
    checked = {"report_path": str(report_path), "report": without_polygons(report),
               "unchecked_symbols": unchecked if isinstance(unchecked, list) else data.get("unchecked_symbols", [])}
    if check_only:
        return {**data, **checked, "status": "checked", "visual_review": "not_rendered"}
    pages_pdf = output / "pages.pdf"
    pages = [{extension: str(output / f"page{n}.{extension}") for extension in ("png", "svg", "pdf")}
             for n in range(1, count + 1)]
    expected = {pages_pdf, *(Path(path) for page in pages for path in page.values())}
    if not output.is_dir() or set(output.iterdir()) != expected or any(
        not path.is_file() or not path.stat().st_size for path in expected
    ):
        raise ValueError("The output directory does not contain the complete set of A4 exports.")
    sheets = [(int(match[1] or 1), str(path)) for path in work.iterdir()
              if (match := REVIEW_PNG.fullmatch(path.name)) and path.is_file()]
    return {**data, **checked, "status": "generated", "output_dir": str(output),
            "pages_pdf": str(pages_pdf), "page_files": pages,
            "review_sheets": [path for _, path in sorted(sheets)], "visual_review": "pending"}


class Mismatch(ValueError):
    """A job cannot be continued with what was sent."""


def continued_job(job_id: str, pages: list[str], reference_name: str | None) -> tuple[Path, dict]:
    """The job that generate_pages continues: it holds the same pages as sources and has no output/.

    -> (the job, its saved request). ValueError names what differs, FileExistsError when output/
    is already there. The strokes cache of the job keeps the model from writing the pages again.
    """
    job = job_folder(job_id)
    work = job / "work"
    saved = read_json(work / "request.json",
                      "The job has no work/request.json: only jobs of generate_pages can be continued.")
    if (job / "output").exists():
        raise FileExistsError(f"The job already has its pages in {job / 'output'}.")
    names = [Path(path).name for path in saved["source_paths"]]
    if len(names) != len(pages):
        raise Mismatch(f"The job has {len(names)} page(s), not {len(pages)}: continue it with the same pages, "
                       "or start a new job.")
    for name, page in zip(names, pages):
        path = work / name
        if not path.is_file() or path.read_bytes().decode("utf-8") != page:
            raise Mismatch(f"{name} of the job differs from the page sent now: continue it with the same pages, "
                           "or start a new job.")
    recorded = (saved.get("reference") or {}).get("name")
    if reference_name is not None and reference_name != recorded:
        raise Mismatch(f"The job was made with reference {recorded!r}, not {reference_name!r}: continue it without "
                       "reference_name, as its own copy of the reference is used.")
    return job, saved


@server.tool(annotations=ToolAnnotations(destructiveHint=False))
async def generate_pages(
    pages: Pages,
    title: Annotated[str, Field(min_length=1, max_length=120)] = "pages",
    seed: Annotated[int, Field(strict=True, ge=-2**31, le=2**31 - 1)] = 42,
    margin_mm: Annotated[float, Field(ge=5, le=15, allow_inf_nan=False)] = 6,
    check_seeds: Annotated[int, Field(strict=True, ge=0, le=30)] = 0,
    check_only: bool = False,
    reference_name: Annotated[str | None, Field(description="Base name of a prepared NPY/TXT pair in references/.")] = None,
    timeout_seconds: Annotated[int, Field(strict=True, ge=1, le=3600)] = 600,
    resume_job_id: Annotated[str | None, Field(description=(
        "job_id of an earlier generate_pages call, to continue it after a layout check, a failure or a timeout "
        "with the same pages: its strokes are kept, and seed, margin_mm, check_seeds, check_only and "
        "timeout_seconds can change."))] = None,
) -> CallToolResult:
    """Run Scrawler locally in a new job, or continue one with resume_job_id; check layout or export A4 files.

    When the generator fails, the answer carries reason and advice from its log; after a timeout it
    says how to continue the job.
    """
    errors = validate_sources(pages)
    if errors:
        return result({"status": "error", "code": "invalid_source", "errors": errors}, error=True)
    try:
        generator_path()
    except RuntimeError as exc:
        return result({"status": "error", "code": "setup_error", "message": str(exc)}, error=True)
    continued, sample = None, None
    if resume_job_id is None:
        try:
            sample = reference_files(reference_name)
        except (OSError, ValueError) as exc:
            return result({"status": "error", "code": "setup_error", "message": str(exc)}, error=True)
    else:
        try:
            continued = continued_job(resume_job_id, pages, reference_name)
        except FileExistsError as exc:
            return result({"status": "error", "code": "already_generated", "job_id": resume_job_id,
                           "message": str(exc), "advice": ALREADY_GENERATED}, error=True)
        except Mismatch as exc:
            return result({"status": "error", "code": "resume_mismatch", "job_id": resume_job_id,
                           "message": str(exc)}, error=True)
        except (OSError, ValueError, KeyError, TypeError) as exc:
            return result({"status": "error", "code": "job_error", "message": str(exc)}, error=True)

    async with GENERATION_LOCK:
        data = {}
        try:
            async with exclusive_generation():
                label = title
                if continued:
                    job, saved = continued
                    work = job / "work"
                    data.update(job_id=job.name, job_dir=str(job))
                    if (job / "output").exists():  # a call that ran meanwhile finished this job
                        return result({**data, "status": "error", "code": "already_generated",
                                       "message": f"The job already has its pages in {job / 'output'}.",
                                       "advice": ALREADY_GENERATED}, error=True)
                    number = next_number(work, REQUEST)
                    (work / "request.json").replace(work / f"request-{number}.json")
                    with suppress(OSError):  # the log of the earlier run stays next to its request
                        (work / "generation.log").replace(work / f"generation-{number}.log")
                    paths = [work / Path(path).name for path in saved["source_paths"]]
                    reference, label = saved.get("reference"), saved.get("title", title)
                else:
                    job = create_job(title)
                    work = job / "work"
                    reference_copy = work / "reference"
                    reference_copy.mkdir(parents=True)
                    paths = [work / source_name(i) for i in range(1, len(pages) + 1)]
                    for path, page in zip(paths, pages):
                        path.write_text(page, encoding="utf-8", newline="")
                    shutil.copyfile(sample[1], reference_copy / "sample.npy")
                    (reference_copy / "sample.txt").write_bytes(sample[2])
                    reference = {"kind": sample[0], "name": sample[1].stem}
                data.update(job_id=job.name, job_dir=str(job), resumed=continued is not None)
                log = work / "generation.log"
                command = generator_command(paths, work, seed, margin_mm, check_seeds, check_only)
                data.update(source_paths=[str(path) for path in paths], log_path=str(log), reference=reference)
                (work / "request.json").write_text(json.dumps(
                    {**data, "title": label, "seed": seed, "margin_mm": margin_mm, "check_seeds": check_seeds,
                     "check_only": check_only, "timeout_seconds": timeout_seconds, "command": command},
                    ensure_ascii=False, indent=2), encoding="utf-8")
                exit_code, stopped = await run_or_timeout(command, log, timeout_seconds, RESUME_AFTER_TIMEOUT)
                if stopped:
                    return result({**data, **stopped}, error=True)
                data.update(log_summary(log, include_tail=bool(exit_code), failed=bool(exit_code)), exit_code=exit_code)
                if exit_code:
                    return result({**data, "status": "error", "code": "generation_failed",
                                   "message": "generate.py returned an error. See generation.log."}, error=True)
                return result(finish(job, data, len(paths), check_only))
        except Busy as exc:
            return result({**data, "status": "error", "code": "busy", "message": str(exc)}, error=True)
        except (OSError, ValueError, KeyError, TypeError) as exc:
            return result({**data, "status": "error", "code": "job_error", "message": str(exc)}, error=True)


def kept_attempts(job: Path) -> list[Path]:
    """work/attempt-N folders of a job, by number."""
    work = job / "work"
    return sorted((path for path in work.iterdir() if path.is_dir() and ATTEMPT.fullmatch(path.name)),
                  key=lambda path: int(ATTEMPT.fullmatch(path.name)[1])) if work.is_dir() else []


def artifact_png(job_id: str, filename: str) -> Path:
    """The PNG that inspect_image names: pageN.png of output/, a review sheet of work/, or attempt-N/<either>."""
    job = job_folder(job_id)
    kept = kept_attempts(job)
    if KEPT_PNG.fullmatch(filename):
        path = job / "work" / filename
        if path.is_file():
            return path
        names = ", ".join(f"{attempt.name}/" for attempt in kept) or "none"
        raise ValueError(f"{filename} is not in that job. Kept earlier pages: {names}.")
    if PAGE_PNG.fullmatch(filename):
        folder, things = "output", "pages"
    elif REVIEW_PNG.fullmatch(filename):
        folder, things = "work", "review sheets"
    else:
        raise ValueError("Use a page PNG or a review-sheet PNG of that job, such as page1.png, review-sheet.png "
                         "or attempt-2/page1.png.")
    path = job / folder / filename
    if path.is_file():
        return path
    message = f"{filename} is not in {folder + '/'}"
    if kept:  # a redraw is running or was interrupted: the last attempt folder that keeps the file is named
        latest = next((attempt for attempt in reversed(kept) if (attempt / filename).is_file()), kept[-1])
        raise ValueError(message + f": the pages are being drawn again or a redraw was interrupted. The previous "
                         f"{things} are in work/{latest.name}/: open {latest.name}/{filename}.")
    if things == "review sheets":
        raise ValueError(message + ": this job has no review sheet, because nothing is flagged or it was only "
                         "checked for layout.")
    raise ValueError(message + ": the pages are being drawn again or a redraw was interrupted, and no earlier pages "
                     "are kept in this job.")


def png_bytes(path: Path, max_side: int, box=None, zoom: float = 1) -> bytes:
    """A PNG as PNG bytes: a crop of the original when box is given, enlarged zoom times,
    and shrunk where its longer side exceeds max_side pixels."""
    with PillowImage.open(path, formats=["PNG"]) as image:
        width, height = image.size
        if box is not None:
            left, top, right, bottom = box
            if not (0 <= left < right <= width and 0 <= top < bottom <= height):
                raise ValueError(f"Crop must be nonempty and fit inside {width} × {height} pixels.")
            image = image.crop(box)
        if zoom > 1:
            image = image.resize((round(image.width * zoom), round(image.height * zoom)), PillowImage.Resampling.LANCZOS)
        image.thumbnail((max_side, max_side), PillowImage.Resampling.LANCZOS)
        with io.BytesIO() as data:
            image.save(data, format="PNG")
            return data.getvalue()


@server.tool(annotations=ToolAnnotations(readOnlyHint=True), structured_output=False)
def inspect_image(
    job_id: str,
    filename: str,
    box: Annotated[tuple[int, int, int, int] | None, Field(description="Pixel bounds [left, top, right, bottom] in the original PNG.")] = None,
    max_side: Annotated[int, Field(strict=True, ge=400, le=2400)] = 2000,
) -> list[TextContent | ImageContent]:
    """Return one generated PNG to the MCP client, optionally cropped for visual review.

    filename also names the pages of an earlier run of the job: attempt-N/page1.png, attempt-N/review-sheet.png.
    """
    path = artifact_png(job_id, filename)
    with PillowImage.open(path, formats=["PNG"]) as image:
        width, height = image.size
    preview = Image(data=png_bytes(path, max_side, box), format="png").to_image_content()
    caption = f"{filename} · original {width} × {height} px · crop {list(box) if box else 'full'}"
    return [TextContent(type="text", text=caption), preview]


def read_json(path: Path, missing: str) -> object:
    if not path.is_file():
        raise ValueError(missing)
    return json.loads(path.read_text(encoding="utf-8"))


def pieces_of(report, page: int) -> list[dict]:
    """The fragments drawn on one page in writing order, each with the index of its row."""
    return [dict(piece, row=index) for index, row in enumerate(report["pages"][page - 1]["rows"])
            for piece in row["pieces"]]


def select_pieces(report, fragment: Fragment) -> list[dict]:
    """The fragments of one page that a request names; ValueError when the name is ambiguous or fits nothing."""
    page = fragment.page
    if page > len(report["pages"]):
        raise ValueError(f"The job has {len(report['pages'])} page(s), so there is no page {page}.")
    pieces = pieces_of(report, page)
    if sum(name is not None for name in (fragment.text, fragment.row, fragment.box)) != 1:
        raise ValueError(f"Name the fragment on page {page} by exactly one of text, row or box.")
    named = f"row {fragment.row}" if fragment.row is not None else "the box"
    if fragment.text is not None:
        text = fragment.text.strip()
        if not text:  # an empty text would be part of every fragment
            raise ValueError(f"The text of a fragment on page {page} must not be blank.")
        named = f"text {text!r}"
        found = [piece for piece in pieces if piece["text"] == text]
        if not found:  # a part of a longer fragment, such as a formula without its full stop
            longer = {piece["text"]: (piece["row"], piece["variant"]) for piece in reversed(pieces)
                      if text in piece["text"]}
            if len(longer) > 1:
                candidates = "; ".join(f"{name[:60]!r} (row {place[0]}, variant {place[1]})"
                                       for name, place in sorted(longer.items()))
                raise ValueError(f"On page {page}, {text!r} is part of more than one fragment: {candidates}. "
                                 "Name the text exactly as reported, or use row, box or variant.")
            found = [piece for piece in pieces if piece["text"] in longer]
    elif fragment.row is not None:
        found = [piece for piece in pieces if piece["row"] == fragment.row]
    else:
        left, top, right, bottom = fragment.box
        if not (0 <= left < right <= PNG_SIZE[0] and 0 <= top < bottom <= PNG_SIZE[1]):
            raise ValueError(f"The box must be nonempty and lie inside {PNG_SIZE[0]} × {PNG_SIZE[1]} pixels.")
        left, right = (value * PAGE_W / PNG_SIZE[0] for value in (left, right))
        top, bottom = (value * PAGE_H / PNG_SIZE[1] for value in (top, bottom))
        found = [piece for piece in pieces if piece["box_mm"][0] < right and piece["box_mm"][2] > left
                 and piece["box_mm"][1] < bottom and piece["box_mm"][3] > top]
    if fragment.variant is not None:
        variants = sorted({piece["variant"] for piece in found})
        found = [piece for piece in found if piece["variant"] == fragment.variant]
        if variants and not found:
            raise ValueError(f"On page {page}, {named} is drawn in variant {variants}, "
                             f"not in variant {fragment.variant}.")
    if not found:
        listed = "; ".join(f"row {piece['row']}: {piece['text'][:40]}" for piece in pieces)
        raise ValueError(f"No fragment on page {page} is named by {fragment.model_dump(exclude_none=True)}. "
                         f"Fragments of this page: {listed[:4000]}")
    return found


def resolve_fragments(report, cache, fragments) -> list[dict]:
    """The fragments to draw again, each once, with page, kind, text, variant, box_mm and row."""
    chosen, seen = [], set()
    for fragment in fragments:
        for piece in select_pieces(report, fragment):
            key = piece["kind"], piece["text"], piece["variant"]
            if key not in seen:
                seen.add(key)
                variants = cache.get(piece["kind"], {}).get(piece["text"])
                if not variants or piece["variant"] >= len(variants):
                    raise ValueError(f"The strokes cache has no variant {piece['variant']} of {key[0]} {key[1]!r}.")
                chosen.append(dict(piece, page=fragment.page))
    if len(chosen) > MAX_REDRAWN:
        raise ValueError(f"{len(chosen)} distinct fragments are named; one call draws again at most "
                         f"{MAX_REDRAWN}. Narrow the request: name fragments by text with variant or by row, "
                         "or call again for the rest.")
    return chosen


def archive_output(job: Path) -> tuple[int, Path | None]:
    """output/ of a job becomes work/attempt-N, with the report, review sheets and strokes cache of these pages.

    -> (N, the attempt folder, or None when an earlier call has already archived the pages
    and its run failed, so that a new call can try again). The generator publishes only
    into a missing output folder; the previous pages are kept. The review sheets leave
    work/ first: the next run writes its own, and fewer of them may be needed. The strokes
    cache goes along, so that a redraw can be undone.
    """
    work, output = job / "work", job / "output"
    number = next_number(work, ATTEMPT, REDRAW)
    sheets = sorted(work.glob("review-sheet*.png"))
    if not output.is_dir():
        if number == 1:  # neither an attempt nor a noted run: this job never had pages
            raise ValueError("The job has no rendered pages in output/, so there is nothing to draw again.")
        attempt = None
    else:
        attempt = work / f"attempt-{number}"
        output.rename(attempt)
        for path in (work / "layout-report.json", work / "ink-cache.json", *sheets):
            if path.is_file():
                shutil.copy2(path, attempt / path.name)
    for sheet in sheets:
        sheet.unlink()
    return number, attempt


def write_rejected(work: Path, chosen: list[dict], number: int) -> object:
    """work/rejected.json names the fragments for ink.py, which applies it once.

    -> the request it replaces. The note keeps the applied request of every run apart from the others.
    """
    entries = [{"kind": piece["kind"], "text": piece["text"], "variant": piece["variant"],
                "note": f"redraw {number}, page {piece['page']}"} for piece in chosen]
    path = work / "rejected.json"
    replaced = []
    # A file that is still there was left by a run stopped before the ink stage could apply it:
    # ink.py renames the request only once every fragment of it is drawn and saved.
    if path.is_file():
        text = path.read_text(encoding="utf-8-sig")
        try:
            replaced = json.loads(text)
        except ValueError:
            replaced = text[:500]
    path.write_text(json.dumps(entries, ensure_ascii=False, indent=2), encoding="utf-8")
    return replaced


def position_now(report, piece: dict) -> dict | None:
    """Where the new report has a redrawn fragment again, with the notes about it; None when it is gone."""
    key = piece["kind"], piece["text"], piece["variant"]
    quality = report.get("quality")
    flagged = quality.get("flagged", []) if isinstance(quality, dict) else []
    for found in pieces_of(report, piece["page"]):
        if (found["kind"], found["text"], found["variant"]) == key:
            notes = next((entry.get("notes") for entry in flagged
                          if (entry.get("page"), entry.get("kind"), entry.get("text"), entry.get("variant"))
                          == (piece["page"], *key)), {})
            return {"row": found["row"], "box_mm": found["box_mm"], "notes": notes or {}}
    return None


def crop_boxes(report, keys, page: int) -> list[tuple[int, tuple[int, int, int, int]]]:
    """Pixel boxes around the rows of one page in which fragments were drawn again, with the row index."""
    boxes = {}
    for piece in pieces_of(report, page):
        if (piece["kind"], piece["text"], piece["variant"]) in keys:
            x0, y0, x1, y1 = boxes.get(piece["row"], piece["box_mm"])
            a, b, c, d = piece["box_mm"]
            boxes[piece["row"]] = [min(x0, a), min(y0, b), max(x1, c), max(y1, d)]
    horizontal, vertical = PNG_SIZE[0] / PAGE_W, PNG_SIZE[1] / PAGE_H
    return [(row, (max(0, int((x0 - 4) * horizontal)), max(0, int((y0 - 3.5) * vertical)),
                   min(PNG_SIZE[0], int((x1 + 4) * horizontal) + 1), min(PNG_SIZE[1], int((y1 + 3.5) * vertical) + 1)))
            for row, (x0, y0, x1, y1) in sorted(boxes.items())]


@server.tool(annotations=ToolAnnotations(destructiveHint=False))
async def redraw_fragments(
    job_id: str,
    fragments: Fragments,
    max_side: Annotated[int, Field(strict=True, ge=400, le=2400)] = 2000,
    timeout_seconds: Annotated[int, Field(strict=True, ge=1, le=3600)] = 600,
    check_seeds: Annotated[int, Field(strict=True, ge=0, le=30, description=(
        "Replaces the check_seeds of the original run: the pages are also laid out for this many following seeds, "
        "or for none when 0."))] = 0,
) -> CallToolResult:
    """Draw the named fragments of a generated job again and return the updated page PNGs.

    Only the named fragments get new strokes; everything else comes from the job's strokes
    cache with the seed, margin and reference of the original run, at the scale of its report.
    When the pages no longer fit at that scale, they are laid out anew and scale_changed is
    true: then every page changed. The previous pages, their report, review sheets and strokes
    cache are kept in work/attempt-N. At most 12 distinct fragments are drawn again, and the
    answer carries at most 4 page PNGs and 8 enlarged crops of redrawn rows (pages_omitted and
    crops_omitted count the rest), the new report, and redrawn[].now: where each fragment is
    now and whether it is still flagged. check_seeds replaces the check of the original run.
    """
    data = {"job_id": job_id}
    try:
        job = job_folder(job_id)
        work, output = job / "work", job / "output"
        request = read_json(work / "request.json",
                            "The job has no work/request.json: only jobs of generate_pages can be redrawn.")
        report = read_json(work / "layout-report.json",
                           "The job has no work/layout-report.json: it was only checked for layout, "
                           "or its generation did not finish.")
        try:
            cache = read_json(work / "ink-cache.json",
                              "The job has no work/ink-cache.json: its generation did not finish.")
            if not isinstance(cache, dict) or not isinstance(cache.get("items"), dict):
                raise ValueError("work/ink-cache.json is damaged or was written by another version of Scrawler.")
        except json.JSONDecodeError as exc:
            raise ValueError(f"work/ink-cache.json is damaged: not valid JSON ({exc}).") from exc
        cache = cache["items"]
        if any("pieces" not in row for page in report["pages"] for row in page["rows"]):
            raise ValueError("The report of this job lists no fragments. Generate the pages again before redrawing.")
        # Paths built from the job folder: the absolute paths of the request break when the checkout moves.
        paths = [work / Path(path).name for path in request["source_paths"]]
        generator_path()
        data.update(job_dir=str(job))
    except RuntimeError as exc:
        return result({**data, "status": "error", "code": "setup_error", "message": str(exc)}, error=True)
    except (OSError, ValueError, KeyError, TypeError) as exc:
        damaged = {"advice": DAMAGED_CACHE} if "ink-cache.json is damaged" in str(exc) else {}
        return result({**data, "status": "error", "code": "job_error", "message": str(exc), **damaged}, error=True)
    try:
        chosen = resolve_fragments(report, cache, fragments)
    except ValueError as exc:
        return result({**data, "status": "error", "code": "invalid_fragments", "message": str(exc)}, error=True)

    async with GENERATION_LOCK:
        try:
            async with exclusive_generation():
                number, attempt = archive_output(job)
                replaced = write_rejected(work, chosen, number)
                keys = {(piece["kind"], piece["text"], piece["variant"]) for piece in chosen}
                named = sorted({fragment.page for fragment in fragments})
                # The same cached strokes serve every page where the fragment is repeated.
                changed = {n for n in range(1, len(report["pages"]) + 1)
                           if any((piece["kind"], piece["text"], piece["variant"]) in keys
                                  for piece in pieces_of(report, n))}
                scale = report.get("size_factor"), report.get("density")
                pinned = None if None in scale else scale  # the layout scale of the earlier pages, when known
                log = work / f"redraw-{number}.log"
                command = generator_command(paths, work, request["seed"], request["margin_mm"], check_seeds,
                                            scale=pinned)
                kept = " The previous pages are in previous_output." if attempt else " No pages were replaced."
                data.update(redrawn=chosen, previous_output=str(attempt) if attempt else None,
                            replaced_request=replaced, also_changed_pages=sorted(changed - set(named)),
                            log_path=str(log), reference=request.get("reference"), check_seeds=check_seeds,
                            size_factor_before=scale[0], density_before=scale[1])
                noted = {**data, "command": command, "timeout_seconds": timeout_seconds}
                (work / f"redraw-{number}.json").write_text(json.dumps(noted, ensure_ascii=False, indent=2),
                                                            encoding="utf-8")
                exit_code, stopped = await run_or_timeout(command, log, timeout_seconds, REDRAW_AFTER_TIMEOUT)
                if exit_code and pinned is not None and layout_failed_at_fixed_scale(log):
                    # The fragment drawn again no longer fits at the scale of the earlier pages: lay them out anew.
                    number += 1
                    log = work / f"redraw-{number}.log"
                    command = generator_command(paths, work, request["seed"], request["margin_mm"], check_seeds)
                    data.update(log_path=str(log), scale_released=True)
                    (work / f"redraw-{number}.json").write_text(json.dumps(
                        {**data, "command": command, "timeout_seconds": timeout_seconds}, ensure_ascii=False, indent=2),
                        encoding="utf-8")
                    exit_code, stopped = await run_or_timeout(command, log, timeout_seconds, REDRAW_AFTER_TIMEOUT)
                if stopped:
                    return result({**data, **stopped,
                                   "message": stopped["message"] + kept + " A new call draws the fragments again."},
                                   error=True)
                data.update(log_summary(log, include_tail=bool(exit_code), failed=bool(exit_code)), exit_code=exit_code)
                if exit_code:
                    return result({**data, "status": "error", "code": "generation_failed",
                                   "message": f"generate.py returned an error.{kept} See the log. A new call draws the "
                                              "fragments again."}, error=True)
                data = finish(job, data, len(paths), False)
                after = data["report"].get("size_factor"), data["report"].get("density")
                changed_scale = after[0] != scale[0] if scale[1] is None else after != scale
                if changed_scale:  # every page is laid out differently
                    changed = set(range(1, len(paths) + 1))
                data.update(scale_changed=changed_scale, size_factor_after=after[0], density_after=after[1],
                            also_changed_pages=sorted(changed - set(named)))
                for piece in data["redrawn"]:
                    piece["now"] = position_now(data["report"], piece)
                # The named pages come first, then the other pages that changed; the limits count the whole answer.
                order = [n for n in named if n in changed] + sorted(changed - set(named))
                pages_to_show = [(page, crop_boxes(data["report"], keys, page)) for page in order]
                shown_pages = min(len(pages_to_show), MAX_PAGE_IMAGES)
                shown_crops = min(sum(len(boxes) for _, boxes in pages_to_show), MAX_CROPS)
                data.update(pages_omitted=len(pages_to_show) - shown_pages,
                            crops_omitted=sum(len(boxes) for _, boxes in pages_to_show) - shown_crops)
                content = [TextContent(type="text", text=json.dumps(data, ensure_ascii=False))]
                for page, _ in pages_to_show[:shown_pages]:
                    content += [TextContent(type="text", text=f"page{page}.png"),
                                Image(data=png_bytes(output / f"page{page}.png", max_side), format="png")
                                .to_image_content()]
                budget = shown_crops
                for page, boxes in pages_to_show:
                    for row, box in boxes[:budget]:
                        budget -= 1
                        zoom = max(1, min(CROP_ZOOM, max_side / (box[2] - box[0])))
                        content += [TextContent(type="text", text=f"page{page}.png · row {row} drawn again"),
                                    Image(data=png_bytes(output / f"page{page}.png", max_side, box, zoom),
                                          format="png").to_image_content()]
                return CallToolResult(structuredContent=data, content=content)
        except Busy as exc:
            return result({**data, "status": "error", "code": "busy", "message": str(exc)}, error=True)
        except (RuntimeError, OSError, ValueError, KeyError, TypeError) as exc:
            return result({**data, "status": "error", "code": "job_error", "message": str(exc)}, error=True)


if __name__ == "__main__":
    server.run(transport="stdio")
