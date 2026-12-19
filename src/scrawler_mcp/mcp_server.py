"""Local STDIO MCP entry point for the Scrawler A4 generator.

Copyright 2026 Scrawler MCP contributors.
"""

import asyncio
import io
import json
import os
import re
import shutil
import signal
import sys
from contextlib import suppress
from datetime import UTC, datetime
from inspect import Signature, signature
from pathlib import Path
from typing import IO, Annotated, TypedDict, get_type_hints
from uuid import uuid4

from anyio import CancelScope
from mcp.server.fastmcp import FastMCP, Image
from mcp.types import (
    CallToolResult,
    ImageContent,
    TextContent,
    ToolAnnotations,
)
from PIL import Image as PillowImage
from pydantic import BaseModel, Field

from scrawler_mcp.runtime import (
    ROOT,
    TOOLS,
    environment_python,
    search_path,
    tool_path,
)
from scrawler_mcp.source import parse_marked_page

MAX_PAGES = 30
MAX_CHARACTERS = 250_000
JOB_ID = re.compile(r"\d{4}-\d{2}-\d{2}_mcp_[\w-]{1,40}_[a-f0-9]{12}")
REFERENCE_NAME = re.compile(r"[\w-]{1,80}")
PAGE_PNG = re.compile(r"page[1-9][0-9]*\.png")
REVIEW_PNG = re.compile(r"review-sheet(?:-([1-9][0-9]*))?\.png")
CONTROL = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\ud800-\udfff]")
GENERATION_LOCK = asyncio.Lock()

PageText = Annotated[str, Field(min_length=1, max_length=100_000)]
Pages = Annotated[
    list[PageText],
    Field(
        min_length=1,
        max_length=MAX_PAGES,
        description=(
            "One fully marked A4 TXT source per array item, in page order."
        ),
    ),
]


class ValidationResult(TypedDict):
    """Page count and source diagnostics from the validation tool."""

    valid: bool
    page_count: int
    errors: list[str]


INSTRUCTIONS = r"""
Scrawler renders supplied text into handwritten A4 pages. When the user
supplies a solution, preserve its content, order and notation. When asked to
solve an exercise, solve and verify it yourself before sending it to
Scrawler. Include the requested steps and answers and write complete LaTeX
formulas between single $ delimiters. Use one string per page, starting with
// @page id=01 format=A4. Put all writing inside // @block id=B01
role=setup|calculation|generalization|continuation ... // @endblock,
choosing one role. For a numbered setup, include task=12 and put 12 on the
first line of the block. Use // @figure id=F01 anchor=B01 after=task_number
side=right width_pct=33 height_mm=auto min_height_mm=40 as a single
directive when a blank figure area is needed. Write answers on a normal line
without \boxed. Leave line placement to the generator.

Call validate_pages for source syntax diagnostics. Call
generate_pages(check_only=true) to check whether the supplied pages and
successive seeds fit. A normal generate_pages call returns the PDF, per-page
paths, review sheet paths and automatic report. The default style uses a
prepared personal my_line pair when available or the public upstream HWR200
sample otherwise. Report which was used. Only use a custom sample with the
writer's consent.

Open the review-sheet PNGs and then every page PNG with inspect_image. Use
pixel crops when a detail is too small to read. Compare text and formulas
with the source, including signs, limits, fractions, radicals, subscripts
and superscripts. Read the quality summary and recognition warnings. Say
which images you actually inspected. The model can omit or alter letters and
make errors in formulas. If a fragment needs redrawing, follow the local
rejected.json procedure in docs/review.md. The MCP tools preserve each job
folder.
""".strip()

server = FastMCP("Scrawler", instructions=INSTRUCTIONS)


def source_name(index: int) -> str:
    """Build a file name from the page index.

    Returns:
        The TXT file name for a one-based page number.

    """
    return f"page_{index:02d}.txt"


def _check_page(page: str, name: str) -> None:
    if CONTROL.search(page):
        msg = f"{name}: source contains a control character or invalid Unicode"
        raise ValueError(msg)
    parse_marked_page(page, name)


def validate_sources(pages: list[str]) -> list[str]:
    """Check the combined size and syntax of all submitted pages.

    Returns:
        Diagnostics in page order.

    """
    if sum(map(len, pages)) > MAX_CHARACTERS:
        return ["The combined source exceeds 250,000 characters."]
    errors = []
    for index, page in enumerate(pages, 1):
        name = source_name(index)
        try:
            _check_page(page, name)
        except (ValueError, RecursionError) as exc:
            errors.append(str(exc))
    return errors


@server.tool(annotations=ToolAnnotations(readOnlyHint=True))
def validate_pages(pages: Pages) -> ValidationResult:
    """Check marked source syntax before starting generation.

    Returns:
        Validity, page count and errors with file and line numbers.

    """
    errors = validate_sources(pages)
    return {"valid": not errors, "page_count": len(pages), "errors": errors}


def reference_files(name: str | None) -> tuple[str, Path, bytes]:
    """Read a prepared handwriting reference from the checkout.

    Returns:
        The sample kind, NPY path and transcript bytes.

    Raises:
        ValueError: A reference is invalid, missing or empty.

    """
    references = ROOT / "references"
    if name is not None and (
        not REFERENCE_NAME.fullmatch(name) or Path(name).is_reserved()
    ):
        msg = (
            "reference_name must be a simple base name from references/ "
            "without an extension."
        )
        raise ValueError(msg)
    sample = name or "my_line"
    npy = references / f"{sample}.npy"
    txt = references / f"{sample}.txt"
    if name is not None or (npy.is_file() and txt.is_file()):
        if any(
            not path.is_file() or path.resolve().parent != references.resolve()
            for path in (npy, txt)
        ):
            msg = (
                f"Expected references/{sample}.npy and "
                f"references/{sample}.txt under references/."
            )
            raise ValueError(msg)
        transcription = txt.read_bytes()
        if not transcription.decode("utf-8-sig").strip():
            msg = f"The UTF-8 transcription references/{sample}.txt is empty."
            raise ValueError(msg)
        return ("personal" if name is None else "custom"), npy, transcription

    examples = ROOT / "model" / "examples"
    npy, metadata = examples / "ref_hwr200.npy", examples / "ref_hwr200.json"
    if not npy.is_file() or not metadata.is_file():
        msg = (
            "No complete references/my_line pair or upstream "
            "model/examples/ref_hwr200 sample was found."
        )
        raise ValueError(msg)
    document = json.loads(metadata.read_text(encoding="utf-8-sig"))
    text = document.get("text") if isinstance(document, dict) else None
    if not isinstance(text, str) or not text.strip():
        msg = "The public HWR200 sample is missing its transcription."
        raise ValueError(msg)
    return "public_hwr200", npy, text.encode("utf-8")


def generator_path() -> list[str]:
    """Check the generation environment before accepting a job.

    Returns:
        The command prefix for the local generator.

    Raises:
        RuntimeError: The model environment or uv is missing.

    """
    missing = []
    if not environment_python(ROOT / "model/.venv").is_file():
        missing.append("model/.venv")
    if tool_path("uv") is None:
        missing.append("uv")
    if missing:
        msg = (
            f"Missing {', '.join(missing)}. Follow docs/setup.md to prepare "
            "the generator."
        )
        raise RuntimeError(msg)
    return [sys.executable, "-X", "utf8", str(TOOLS / "generate.py")]


CREATE_NO_WINDOW = 0x08000000


def generations_dir() -> Path:
    """Locate the job root inside the checkout.

    Returns:
        The directory containing generated jobs.

    Raises:
        ValueError: The directory points outside the checkout.

    """
    directory = ROOT / "generations"
    if directory.resolve() != directory:
        msg = (
            "generations/ must be located directly inside the Scrawler "
            "checkout."
        )
        raise ValueError(msg)
    return directory


def create_job(title: str) -> Path:
    """Allocate a unique job directory.

    Returns:
        The newly created path.

    """
    base = generations_dir()
    base.mkdir(exist_ok=True)
    label = re.sub(r"[^\w-]+", "_", title.strip()).strip("_-")[:40] or "pages"
    while True:
        job = base / (
            f"{datetime.now(UTC).astimezone().date().isoformat()}_mcp_{label}_{uuid4().hex[:12]}"
        )
        with suppress(FileExistsError):
            job.mkdir()
            return job


async def _kill_tree(process: asyncio.subprocess.Process) -> None:
    if sys.platform == "win32":
        taskkill = (
            Path(os.environ.get("SYSTEMROOT", r"C:\Windows"))
            / "System32/taskkill.exe"
        )
        with suppress(OSError, TimeoutError):
            command = await asyncio.create_subprocess_exec(
                str(taskkill),
                "/T",
                "/F",
                "/PID",
                str(process.pid),
                stdout=asyncio.subprocess.DEVNULL,
                stderr=asyncio.subprocess.DEVNULL,
                creationflags=CREATE_NO_WINDOW,
            )
            try:
                await asyncio.wait_for(command.wait(), 10)
            finally:
                if command.returncode is None:
                    command.kill()
                    await command.wait()
    elif hasattr(os, "killpg") and hasattr(signal, "SIGKILL"):
        with suppress(OSError):
            os.killpg(process.pid, signal.SIGKILL)


async def stop_generation(process: asyncio.subprocess.Process) -> None:
    """Stop the generator and its children before releasing the lock."""
    with CancelScope(shield=True):
        if process.returncode is None:
            await _kill_tree(process)
            with suppress(ProcessLookupError):
                process.kill()
        await process.wait()


async def _launch(
    command: list[str], log: IO[bytes]
) -> asyncio.subprocess.Process:
    return await asyncio.create_subprocess_exec(
        *command,
        cwd=ROOT,
        env={**os.environ, "PYTHONUTF8": "1", "PATH": search_path()},
        stdin=asyncio.subprocess.DEVNULL,
        stdout=log,
        stderr=asyncio.subprocess.STDOUT,
        creationflags=CREATE_NO_WINDOW if sys.platform == "win32" else 0,
        start_new_session=sys.platform != "win32",
    )


async def run_generator(
    command: list[str], log_path: Path, seconds: int
) -> int:
    """Run the generator with a deadline and combined output log.

    Returns:
        The child exit code.

    Raises:
        TimeoutError: The generator exceeded the time limit.
        asyncio.CancelledError: The client cancelled the job.

    """
    with log_path.open("wb") as log:
        process = await _launch(command, log)
        try:
            return await asyncio.wait_for(process.wait(), seconds)
        except (TimeoutError, asyncio.CancelledError):
            await stop_generation(process)
            raise


def log_summary(
    log_path: Path, *, include_tail: bool = False
) -> dict[str, object]:
    """Extract a short status from the end of the worker log.

    Returns:
        The status line, unchecked symbols and optional log tail.

    """
    if not log_path.is_file():
        return {}
    with log_path.open("rb") as stream:
        stream.seek(max(0, log_path.stat().st_size - 16384))
        log = stream.read().decode("utf-8", errors="replace")
    lines = [
        re.sub(r"\x1b\[[0-?]*[ -/]*[@-~]", "", line).strip()
        for line in log.splitlines()
    ]
    unchecked = next(
        (
            line.split(":", 1)[1].split()
            for line in reversed(lines)
            if line.startswith("Symbols the classifier does not check:")
        ),
        [],
    )
    summary = {
        "summary": next((line for line in reversed(lines) if line), ""),
        "unchecked_symbols": unchecked,
    }
    if include_tail:
        summary["log_tail"] = "\n".join(line for line in lines if line)[-4000:]
    return summary


def result(data: dict[str, object], *, error: bool = False) -> CallToolResult:
    """Encode a job result for MCP clients.

    Returns:
        Matching structured and text responses.

    """
    return CallToolResult(
        isError=error,
        structuredContent=data,
        content=[
            TextContent(type="text", text=json.dumps(data, ensure_ascii=False))
        ],
    )


def finish(
    job: Path, data: dict[str, object], count: int, *, check_only: bool
) -> CallToolResult:
    """Validate the report and expected set of output files.

    Returns:
        A checked or generated job with its output paths.

    Raises:
        ValueError: The page count or export set is inconsistent.

    """
    work, output = job / "work", job / "output"
    report_path = work / (
        "layout-check.json" if check_only else "layout-report.json"
    )
    report = json.loads(report_path.read_text(encoding="utf-8"))
    if len(report["pages"]) != count:
        msg = f"Expected {count} pages in {report_path.name}."
        raise ValueError(msg)
    checked = {"report_path": str(report_path), "report": report}
    if check_only:
        return result({
            **data,
            **checked,
            "status": "checked",
            "visual_review": "not_rendered",
        })
    pages_pdf = output / "pages.pdf"
    pages = [
        {
            extension: str(output / f"page{n}.{extension}")
            for extension in ("png", "svg", "pdf")
        }
        for n in range(1, count + 1)
    ]
    expected = {
        pages_pdf,
        *(Path(path) for page in pages for path in page.values()),
    }
    if (
        not output.is_dir()
        or set(output.iterdir()) != expected
        or any(
            not path.is_file() or not path.stat().st_size for path in expected
        )
    ):
        msg = (
            "The output directory does not contain the complete set of A4 "
            "exports."
        )
        raise ValueError(msg)
    sheets = [
        (int(match[1] or 1), str(path))
        for path in work.iterdir()
        if (match := REVIEW_PNG.fullmatch(path.name)) and path.is_file()
    ]
    return result({
        **data,
        **checked,
        "status": "generated",
        "output_dir": str(output),
        "pages_pdf": str(pages_pdf),
        "page_files": pages,
        "review_sheets": [path for _, path in sorted(sheets)],
        "visual_review": "pending",
    })


class GenerationRequest(BaseModel):
    """Flat arguments exposed by the generate_pages tool."""

    pages: Pages
    title: Annotated[str, Field(min_length=1, max_length=120)] = "pages"
    seed: Annotated[int, Field(strict=True, ge=-(2**31), le=2**31 - 1)] = 42
    margin_mm: Annotated[float, Field(ge=5, le=15, allow_inf_nan=False)] = 6
    check_seeds: Annotated[int, Field(strict=True, ge=0, le=30)] = 0
    check_only: bool = False
    reference_name: Annotated[
        str | None,
        Field(
            description="Base name of a prepared NPY/TXT pair in references/."
        ),
    ] = None
    timeout_seconds: Annotated[int, Field(strict=True, ge=1, le=3600)] = 600


def _prepare_job(
    request: GenerationRequest,
    generator: list[str],
    sample: tuple[str, Path, bytes],
    data: dict[str, object],
) -> tuple[Path, Path, list[str]]:
    reference_kind, npy, transcription = sample
    job = create_job(request.title)
    data.update(job_id=job.name, job_dir=str(job))
    work = job / "work"
    reference = work / "reference"
    reference.mkdir(parents=True)
    paths = [work / source_name(i) for i in range(1, len(request.pages) + 1)]
    for path, page in zip(paths, request.pages, strict=True):
        path.write_text(page, encoding="utf-8", newline="")
    shutil.copyfile(npy, reference / "sample.npy")
    (reference / "sample.txt").write_bytes(transcription)
    log = work / "generation.log"
    command = [
        *generator,
        "--input",
        *map(str, paths),
        "--seed",
        str(request.seed),
        "--margin-mm",
        str(request.margin_mm),
        "--check-seeds",
        str(request.check_seeds),
        "--reference",
        str(reference / "sample.npy"),
        "--reference-text",
        str(reference / "sample.txt"),
    ]
    if request.check_only:
        command.append("--check-only")
    data.update(
        source_paths=[str(path) for path in paths],
        log_path=str(log),
        reference={"kind": reference_kind, "name": npy.stem},
    )
    (work / "request.json").write_text(
        json.dumps(
            {
                **data,
                **request.model_dump(exclude={"pages", "reference_name"}),
                "command": command,
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )
    return job, log, command


async def _execute_job(
    request: GenerationRequest,
    generator: list[str],
    sample: tuple[str, Path, bytes],
    data: dict[str, object],
) -> CallToolResult:
    job, log, command = _prepare_job(request, generator, sample, data)
    try:
        exit_code = await run_generator(command, log, request.timeout_seconds)
    except TimeoutError:
        return result(
            {
                **data,
                **log_summary(log, include_tail=True),
                "status": "error",
                "code": "timeout",
                "message": (
                    f"Scrawler exceeded {request.timeout_seconds} seconds."
                ),
            },
            error=True,
        )
    data.update(
        log_summary(log, include_tail=bool(exit_code)),
        exit_code=exit_code,
    )
    if exit_code:
        return result(
            {
                **data,
                "status": "error",
                "code": "generation_failed",
                "message": (
                    "generate.py returned an error. See generation.log."
                ),
            },
            error=True,
        )
    return finish(job, data, len(request.pages), check_only=request.check_only)


async def generate_pages(**arguments: object) -> CallToolResult:
    """Check layout or export handwritten A4 pages in a new job.

    Returns:
        A job report and any generated files or error details.

    """
    request = GenerationRequest.model_validate(arguments)
    errors = validate_sources(request.pages)
    if errors:
        return result(
            {"status": "error", "code": "invalid_source", "errors": errors},
            error=True,
        )
    try:
        generator = generator_path()
        reference_kind, npy, transcription = reference_files(
            request.reference_name
        )
    except (RuntimeError, OSError, ValueError) as exc:
        return result(
            {"status": "error", "code": "setup_error", "message": str(exc)},
            error=True,
        )

    async with GENERATION_LOCK:
        data: dict[str, object] = {}
        try:
            return await _execute_job(
                request, generator, (reference_kind, npy, transcription), data
            )
        except (OSError, ValueError, KeyError, TypeError) as exc:
            return result(
                {
                    **data,
                    "status": "error",
                    "code": "job_error",
                    "message": str(exc),
                },
                error=True,
            )


def _generation_signature() -> Signature:
    fields = get_type_hints(GenerationRequest, include_extras=True)
    model = signature(GenerationRequest)
    return model.replace(
        parameters=[
            p.replace(annotation=fields[p.name])
            for p in model.parameters.values()
        ],
        return_annotation=CallToolResult,
    )


generate_pages.__dict__["__signature__"] = _generation_signature()
server.add_tool(
    generate_pages, annotations=ToolAnnotations(destructiveHint=False)
)


def artifact_png(job_id: str, filename: str) -> Path:
    """Resolve a generated page or review sheet by job ID.

    Returns:
        A verified PNG path inside the job.

    Raises:
        ValueError: The job or image name is invalid or missing.

    """
    if not JOB_ID.fullmatch(job_id):
        msg = "Use a job_id returned by generate_pages."
        raise ValueError(msg)
    if PAGE_PNG.fullmatch(filename):
        folder = "output"
    elif REVIEW_PNG.fullmatch(filename):
        folder = "work"
    else:
        msg = "Use a generated page PNG or review-sheet PNG file name."
        raise ValueError(msg)
    path = generations_dir() / job_id / folder / filename
    if path.resolve() != path or not path.is_file():
        msg = "The PNG was not found in that job."
        raise ValueError(msg)
    return path


@server.tool(
    annotations=ToolAnnotations(readOnlyHint=True), structured_output=False
)
def inspect_image(
    job_id: str,
    filename: str,
    box: Annotated[
        tuple[int, int, int, int] | None,
        Field(
            description=(
                "Pixel bounds [left, top, right, bottom] in the original PNG."
            )
        ),
    ] = None,
    max_side: Annotated[int, Field(strict=True, ge=400, le=2400)] = 2000,
) -> list[TextContent | ImageContent]:
    """Open a generated PNG for visual review.

    Returns:
        A caption and a resized preview of the requested region.

    Raises:
        ValueError: The crop is empty or outside the image.

    """
    path = artifact_png(job_id, filename)
    with PillowImage.open(path, formats=["PNG"]) as source:
        image = source
        width, height = image.size
        if box is not None:
            left, top, right, bottom = box
            if not (
                0 <= left < right <= width and 0 <= top < bottom <= height
            ):
                msg = (
                    f"Crop must be nonempty and fit inside {width} \u00d7 "
                    f"{height} pixels."
                )
                raise ValueError(msg)
            image = image.crop(box)
        image.thumbnail((max_side, max_side), PillowImage.Resampling.LANCZOS)
        with io.BytesIO() as data:
            image.save(data, format="PNG")
            preview = Image(
                data=data.getvalue(), format="png"
            ).to_image_content()
    caption = (
        f"{filename} · original {width} \u00d7 {height} px · crop "
        f"{list(box) if box else 'full'}"
    )
    return [TextContent(type="text", text=caption), preview]


if __name__ == "__main__":
    server.run(transport="stdio")
