"""Convert a reviewed PDF into marked A4 pages and handwriting.

Copyright 2026 Scrawler MCP contributors.
"""

import argparse
import json
import os
import re
import shutil
import sys
from collections.abc import Generator, Sequence
from contextlib import contextmanager
from datetime import UTC, datetime
from hashlib import file_digest
from itertools import count
from pathlib import Path

from pydantic import ValidationError

from scrawler_mcp import process, runtime
from scrawler_mcp.domain.layout import PaginationPlan
from scrawler_mcp.pdf.content import prepare_content
from scrawler_mcp.pdf.extract import Record, extract_pdf
from scrawler_mcp.pdf.job import PdfJob, PdfOptions, PdfReference, PdfRun
from scrawler_mcp.pdf.markup import Section, build_flow, markup
from scrawler_mcp.render.cache import load_cache
from scrawler_mcp.render.paginate import paginate
from scrawler_mcp.source import parse_marked_page, parse_sources

if sys.platform == "win32":
    import msvcrt
else:
    import fcntl

ROOT = runtime.ROOT
MODEL = ROOT / "model"
PYTHON = runtime.environment_python(MODEL / ".venv")


def _read(path: Path) -> Record:
    return json.loads(path.read_text(encoding="utf-8-sig"))


def _write(path: Path, content: str) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(content, encoding="utf-8")
    temporary.replace(path)


def _json(path: Path, value: object) -> None:
    _write(path, json.dumps(value, ensure_ascii=False, indent=2) + "\n")


def _digest(path: Path) -> str:
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def _new_job(pdf: Path) -> Path:
    name = (
        re.sub(r"[^\w-]+", "_", pdf.stem, flags=re.UNICODE).strip("_")[:65]
        or "document"
    )
    base = (
        ROOT
        / "generations"
        / f"{datetime.now(UTC).astimezone():%Y-%m-%d}_pdf_{name}"
    )
    suffixes = count(2)
    job = base
    while True:
        try:
            job.mkdir()
        except FileExistsError:
            job = base.with_name(f"{base.name}_{next(suffixes)}")
            continue
        work = job / "work"
        work.mkdir()
        return work


def _acquire_lock(fd: int) -> None:
    if sys.platform == "win32":
        if not (hasattr(msvcrt, "locking") and hasattr(msvcrt, "LK_NBLCK")):
            msg = "This Windows runtime lacks file locking support"
            raise RuntimeError(msg)
        msvcrt.locking(fd, msvcrt.LK_NBLCK, 1)
    else:
        if not (
            hasattr(fcntl, "flock")
            and hasattr(fcntl, "LOCK_EX")
            and hasattr(fcntl, "LOCK_NB")
        ):
            msg = "This runtime lacks flock support"
            raise RuntimeError(msg)
        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)


@contextmanager
def _lock(work: Path) -> Generator[None, None, None]:
    # An OS-held lock also releases if the process is interrupted or
    # terminated.
    with (work / ".pdf-job.lock").open("a+b") as lock:
        lock.seek(0)
        try:
            _acquire_lock(lock.fileno())
        except OSError as error:
            msg = f"Another conversion is using {work}."
            raise ValueError(msg) from error
        yield


def _snapshot_reference(
    work: Path, args: argparse.Namespace, job: PdfJob
) -> tuple[Path, Path]:
    directory = work / "pdf-reference"
    paths = (directory / "sample.npy", directory / "sample.txt")
    if not args.reference and all(path.is_file() for path in paths):
        return paths
    directory.mkdir(exist_ok=True)
    if args.reference:
        original = (args.reference, args.reference_text)
    else:
        original = (
            ROOT / "references/my_line.npy",
            ROOT / "references/my_line.txt",
        )
    if not all(path.is_file() for path in original):
        msg = (
            "Handwriting reference is missing. Supply both --reference and "
            "--reference-text."
        )
        raise ValueError(msg)
    for source, target in zip(original, paths, strict=True):
        if source.resolve() != target.resolve():
            shutil.copyfile(source, target)
    job.reference = [
        PdfReference(original=str(source.resolve()), sha256=_digest(target))
        for source, target in zip(original, paths, strict=True)
    ]
    return paths


def _run(
    module: str,
    interpreter: Path | str,
    arguments: Sequence[str | Path | int | float],
    cwd: Path,
) -> None:
    # Same child environment as generate.py: UTF-8 Python and the
    # programs recorded by the installer.
    environment = dict(os.environ, PYTHONUTF8="1", PATH=runtime.search_path())
    completed = process.run(
        [str(interpreter), "-m", module, *map(str, arguments)],
        cwd=cwd,
        env=environment,
    )
    if completed.returncode:
        msg = f"{module} exited with code {completed.returncode}."
        raise RuntimeError(msg)


def _publish_sources(
    work: Path, page_specs: list[list[Section]], figures: list[Record]
) -> list[Path]:
    texts = {
        f"page_{number:02}.txt": markup(number, sections, figures)
        for number, sections in enumerate(page_specs, 1)
    }
    previous = [
        path
        for path in work.glob("page_*.txt")
        if path.is_file()
        and re.fullmatch(r"page_\d+\.txt", path.name)
        and (
            path.name not in texts
            or path.read_text(encoding="utf-8-sig") != texts[path.name]
        )
    ]
    if previous:
        history = work / "pdf-page-history"
        history.mkdir(exist_ok=True)
        archive = history / datetime.now(UTC).astimezone().strftime(
            "%Y%m%d-%H%M%S-%f"
        )
        archive.mkdir()
        for path in previous:
            path.replace(archive / path.name)
    files = []
    for name, value in texts.items():
        path = work / name
        _write(path, value)
        files.append(path)
    return files


def _open_job(
    work: Path, args: argparse.Namespace, overrides: PdfOptions
) -> PdfJob:
    output = work.parent / "output"
    if output.exists():
        msg = (
            f"Output already exists at {output}. Start a new job to "
            "preserve it."
        )
        raise FileExistsError(msg)
    manifest = work / "pdf-job.json"
    src = work / "source.pdf"
    if args.input:
        shutil.copyfile(args.input, src)
        job = PdfJob(
            input=str(args.input.resolve()), source_sha256=_digest(src)
        )
    else:
        saved = _read(manifest)
        if saved["version"] != 1 or _digest(src) != saved["source_sha256"]:
            msg = (
                "The PDF job format or the stored source.pdf changed. Start "
                "a new job."
            )
            raise ValueError(msg)
        job = PdfJob.model_validate(saved)
    options = job.options.merge(overrides)
    job.options = options
    job.runs.append(
        PdfRun(arguments=sys.argv[1:], prepare_only=args.prepare_only)
    )
    _write(manifest, job.manifest_json())

    return job


def _content(work: Path, args: argparse.Namespace, job: PdfJob) -> Record:
    options = job.options
    src = work / "source.pdf"
    manifest = work / "pdf-job.json"
    extract_path = work / "pdf-extracted.json"
    extract_options = {"ocr": options.ocr, "ocr_lang": options.ocr_lang}
    fresh = (
        not extract_path.exists() or job.extraction_options != extract_options
    )
    if fresh:
        extracted = extract_pdf(
            src,
            work,
            ocr={"off": "never"}.get(options.ocr, options.ocr),
            ocr_lang=options.ocr_lang,
        )
        _json(extract_path, extracted)
        job.extraction_options = extract_options
        _write(manifest, job.manifest_json())
    else:
        extracted = _read(extract_path)
    applied_review = work / "pdf-review-applied.json"
    review_file = args.review_file
    if review_file is None and not fresh and applied_review.exists():
        review_file = applied_review
    content = prepare_content(extracted, work, review_file)
    _json(work / "pdf-content.json", content)
    if (
        not content["review_required"]
        and review_file
        and review_file.resolve() != applied_review.resolve()
    ):
        shutil.copyfile(review_file, applied_review)
    return content


def _process(
    work: Path, args: argparse.Namespace, overrides: PdfOptions
) -> int:
    job = _open_job(work, args, overrides)
    options = job.options
    content = _content(work, args, job)
    if content["review_required"]:
        runtime.write_line(f"Review required: {work / 'pdf-review.json'}")
        return 3

    reference, reference_text = _snapshot_reference(work, args, job)
    _write(work / "pdf-job.json", job.manifest_json())
    margin = options.margin_mm
    sections, figures = build_flow(content["pages"], margin)
    plan = _plan(work, sections, figures, (reference, reference_text), options)
    sources = _publish_plan(work, sections, figures, plan, options)
    seed = options.seed
    checked = options.check_seeds
    export_args: list[str | Path | int | float] = [
        *sources,
        "--seed",
        seed,
        "--margin-mm",
        margin,
        "--check-seeds",
        checked,
        "--size-factor",
        plan.scale.size_factor,
        "--density",
        plan.scale.density,
    ]
    if args.prepare_only:
        export_args.append("--check-only")
    _run("scrawler_mcp.render.export", sys.executable, export_args, ROOT)
    runtime.write_line(f"Per-page TXT: {work}")
    if not args.prepare_only:
        runtime.write_line(f"PDF: {work.parent / 'output/pages.pdf'}")
    return 0


def _plan(
    work: Path,
    sections: list[Section],
    figures: list[Record],
    pair: tuple[Path, Path],
    options: PdfOptions,
) -> PaginationPlan:
    margin = options.margin_mm
    reference, reference_text = pair
    draft = work / "pdf-flow.scrawler"
    text = markup(1, sections, figures)
    draft_page = parse_marked_page(text, draft)
    _write(draft, text)
    # The worker exits together with this process and honours
    # SCRAWLER_DISABLE_MKLDNN, as in generate.py.
    _run(
        "scrawler_mcp.render.ink_worker",
        PYTHON,
        [
            "--launcher-pid",
            os.getpid(),
            draft,
            "--ref",
            reference,
            "--ref-text",
            reference_text,
        ],
        MODEL,
    )

    cache = load_cache(work / "ink-cache.json")
    seed = options.seed
    checked = options.check_seeds
    return paginate(
        draft_page.blocks,
        cache,
        seed,
        margin,
        page_count=options.pages or None,
        check_seeds=checked,
        min_size_factor=options.min_size_factor,
    )


def _publish_plan(
    work: Path,
    sections: list[Section],
    figures: list[Record],
    plan: PaginationPlan,
    options: PdfOptions,
) -> list[Path]:
    pages = [page.blocks for page in plan.document.pages]
    by_id = {section.id: section for section in sections}
    page_specs = [[by_id[block.id] for block in page] for page in pages]
    sources = _publish_sources(work, page_specs, figures)
    if parse_sources(sources) != plan.document:
        msg = "Per-page TXT serialization changed the checked content."
        raise ValueError(msg)
    page_numbers = {
        block.id: index
        for index, page in enumerate(pages, 1)
        for block in page
    }
    _json(
        work / "pdf-pagination.json",
        {
            "requested_pages": options.pages or None,
            "size_factor": plan.scale.size_factor,
            "density": plan.scale.density,
            "sources": [path.name for path in sources],
            "pages": [
                [
                    {
                        "id": block.id,
                        "source_items": [
                            x["id"] for x in by_id[block.id].items
                        ],
                    }
                    for block in page
                ]
                for page in pages
            ],
            "figures": [
                {**figure, "output_page": page_numbers[figure["anchor"]]}
                for figure in figures
            ],
        },
    )
    return sources


def _work_folder(args: argparse.Namespace) -> Path:
    if args.input:
        if not args.input.is_file() or args.input.suffix.lower() != ".pdf":
            msg = "Pass an existing .pdf file as --input."
            raise ValueError(msg)
        work = _new_job(args.input)
    else:
        work = Path(args.resume).resolve() / "work"
        if not (work / "pdf-job.json").is_file():
            msg = (
                "--resume must name a job directory containing "
                "work/pdf-job.json."
            )
            raise ValueError(msg)
    return work


def main() -> int:
    """Start or resume PDF conversion.

    Returns:
        Zero on success, 3 for review or 1 on failure.

    """
    cli = argparse.ArgumentParser(description=__doc__)
    start = cli.add_mutually_exclusive_group(required=True)
    start.add_argument("--input", type=Path)
    start.add_argument("--resume", type=Path)
    cli.add_argument("--pages", type=int)
    cli.add_argument("--min-size-factor", type=float)
    cli.add_argument("--ocr", choices=("auto", "always", "off"))
    cli.add_argument("--ocr-lang")
    cli.add_argument("--review-file", type=Path)
    cli.add_argument("--seed", type=int)
    cli.add_argument("--margin-mm", type=float)
    cli.add_argument("--check-seeds", type=int)
    cli.add_argument("--reference", type=Path)
    cli.add_argument("--reference-text", type=Path)
    cli.add_argument("--prepare-only", action="store_true")
    args = cli.parse_args()
    if (args.reference is None) != (args.reference_text is None):
        cli.error(
            "--reference and --reference-text must be supplied together."
        )
    try:
        overrides = PdfOptions.model_validate({
            key: value
            for key, value in vars(args).items()
            if key in PdfOptions.model_fields and value is not None
        })
    except ValidationError as exc:
        error = exc.errors()[0]
        flag = str(error["loc"][0]).replace("_", "-")
        cli.error(f"--{flag}: {error['msg']}")
    try:
        work = _work_folder(args)
        runtime.write_line(f"Job: {work.parent}")
        with _lock(work):
            return _process(work, args, overrides)
    except (
        OSError,
        ValueError,
        RuntimeError,
    ) as error:
        return runtime.report(error)


if __name__ == "__main__":
    sys.exit(main())
