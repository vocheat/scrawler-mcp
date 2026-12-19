"""Local PDF → checked transcription → marked TXT per A4 sheet → Scrawler."""

import argparse
from contextlib import contextmanager
from datetime import datetime
from hashlib import file_digest
from itertools import count
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys

import runtime
from generate import select_reference
from paginate import paginate
from pdf_content import prepare_content
from pdf_extract import extract_pdf
from pdf_markup import build_flow, markup
from source import parse_sources

TOOLS = Path(__file__).resolve().parent
ROOT = TOOLS.parents[1]
MODEL = ROOT / "model"
PYTHON = runtime.environment_python(MODEL / ".venv")
DEFAULTS = {
    "pages": 0, "min_size_factor": None, "ocr": "auto", "ocr_lang": "rus+eng",
    "seed": 42, "margin_mm": 6, "check_seeds": 2,
}


def _read(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def _write(path, content):
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(content, encoding="utf-8")
    temporary.replace(path)


def _json(path, value):
    _write(path, json.dumps(value, ensure_ascii=False, indent=2) + "\n")


def _digest(path):
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def _new_job(pdf):
    name = re.sub(r"[^\w-]+", "_", pdf.stem, flags=re.UNICODE).strip("_")[:65] or "document"
    base = ROOT / "generations" / f"{datetime.now():%Y-%m-%d}_pdf_{name}"
    for i in count(1):
        job = base if i == 1 else base.with_name(f"{base.name}_{i}")
        try:
            job.mkdir(parents=True)  # generations/ itself may still be missing after a fresh installation
        except FileExistsError:
            continue
        work = job / "work"
        work.mkdir()
        return work


@contextmanager
def _lock(work):
    # An OS-held lock also releases if the process is interrupted or terminated.
    with (work / ".pdf-job.lock").open("a+b") as lock:
        if os.name == "nt":
            import msvcrt

            lock.seek(0)
            try:
                msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
            except OSError as error:
                raise ValueError(f"Another conversion is using {work}.") from error
        else:
            import fcntl

            try:
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except OSError as error:
                raise ValueError(f"Another conversion is using {work}.") from error
        yield


def _snapshot_reference(work, args, job):
    """Copy the selected sample into the job, so that --resume keeps it when the default changes."""
    directory = work / "pdf-reference"
    paths = (directory / "sample.npy", directory / "sample.txt")
    if not args.reference and all(path.is_file() for path in paths):
        return paths
    temporary = None
    try:
        # Same choice as generate.py: the explicit pair, else references/my_line.*, else the public sample.
        sample, transcription, temporary = select_reference(args.reference, args.reference_text)
        directory.mkdir(exist_ok=True)
        for source, target in zip((sample, transcription), paths):
            if source.resolve() != target.resolve():
                shutil.copyfile(source, target)
        job["reference"] = [{"original": str(source), "sha256": _digest(target)}
                            for source, target in zip((sample, transcription), paths)]
    finally:
        if temporary is not None:
            temporary.cleanup()
    return paths


def _run(script, interpreter, arguments, cwd):
    # Same child environment as generate.py: UTF-8 Python and the programs recorded by the installer.
    environment = dict(os.environ, PYTHONUTF8="1", PATH=runtime.search_path())
    subprocess.run([str(interpreter), str(TOOLS / script), *map(str, arguments)], cwd=cwd, check=True, env=environment)


def _publish_sources(work, page_specs, figures):
    texts = {f"page_{number:02}.txt": markup(number, sections, figures)
             for number, sections in enumerate(page_specs, 1)}
    previous = [
        path for path in work.glob("page_*.txt") if path.is_file()
        and re.fullmatch(r"page_\d+\.txt", path.name)
        and (path.name not in texts or path.read_text(encoding="utf-8-sig") != texts[path.name])
    ]
    if previous:
        history = work / "pdf-page-history"
        history.mkdir(exist_ok=True)
        archive = history / datetime.now().strftime("%Y%m%d-%H%M%S-%f")
        archive.mkdir()
        for path in previous:
            path.replace(archive / path.name)
    files = []
    for name, value in texts.items():
        path = work / name
        _write(path, value)
        files.append(path)
    return files


def _process(work, args):
    output = work.parent / "output"
    if output.exists():
        raise FileExistsError(f"Output already exists at {output}. Start a new job to preserve it.")
    manifest = work / "pdf-job.json"
    src = work / "source.pdf"
    if args.input:
        shutil.copyfile(args.input, src)
        job = {"version": 1, "input": str(args.input.resolve()), "source_sha256": _digest(src),
               "options": DEFAULTS.copy(), "runs": []}
    else:
        job = _read(manifest)
        if job["version"] != 1 or _digest(src) != job["source_sha256"]:
            raise ValueError("The PDF job format or the stored source.pdf changed. Start a new job.")
    options = job["options"]
    options.update({name: getattr(args, name) for name in DEFAULTS if getattr(args, name) is not None})
    job["runs"].append({"arguments": sys.argv[1:], "prepare_only": args.prepare_only})
    _json(manifest, job)

    extract_path = work / "pdf-extracted.json"
    extract_options = {"ocr": options["ocr"], "ocr_lang": options["ocr_lang"]}
    fresh = not extract_path.exists() or job.get("extraction_options") != extract_options
    if fresh:
        extracted = extract_pdf(src, work, ocr={"off": "never"}.get(options["ocr"], options["ocr"]),
                                ocr_lang=options["ocr_lang"])
        _json(extract_path, extracted)
        job["extraction_options"] = extract_options
        _json(manifest, job)
    else:
        extracted = _read(extract_path)
    applied_review = work / "pdf-review-applied.json"
    review_file = args.review_file
    if review_file is None and not fresh and applied_review.exists():
        review_file = applied_review
    content = prepare_content(extracted, work, review_file)
    _json(work / "pdf-content.json", content)
    if content["review_required"]:
        print(f"Review required: {work / 'pdf-review.json'}", flush=True)
        return 3
    if review_file and review_file.resolve() != applied_review.resolve():
        shutil.copyfile(review_file, applied_review)

    reference, reference_text = _snapshot_reference(work, args, job)
    _json(manifest, job)
    margin = options["margin_mm"]
    sections, figures = build_flow(content["pages"], margin)
    draft = work / "pdf-flow.scrawler"
    _write(draft, markup(1, sections, figures))
    blocks, = parse_sources([draft])
    # The worker exits together with this process and honours SCRAWLER_DISABLE_MKLDNN, as in generate.py.
    _run("ink_worker.py", PYTHON, ["--launcher-pid", os.getpid(), draft, "--ref", reference, "--ref-text", reference_text],
         MODEL)

    cache = _read(work / "ink-cache.json")["items"]
    seed = options["seed"]
    checked = options["check_seeds"]
    pages, size, density = paginate(
        blocks, cache, seed, margin, page_count=options["pages"] or None,
        check_seeds=checked, min_size_factor=options["min_size_factor"],
    )
    by_id = {section.id: section for section in sections}
    page_specs = [[by_id[block.id] for block in page] for page in pages]
    sources = _publish_sources(work, page_specs, figures)
    if parse_sources(sources) != pages:
        raise ValueError("Per-page TXT serialization changed the checked content.")
    page_numbers = {block.id: index for index, page in enumerate(pages, 1) for block in page}
    _json(work / "pdf-pagination.json", {
        "requested_pages": options["pages"] or None, "size_factor": size, "density": density,
        "sources": [path.name for path in sources],
        "pages": [[{"id": block.id, "source_items": [x["id"] for x in by_id[block.id].items]}
                   for block in page] for page in pages],
        "figures": [{**figure, "output_page": page_numbers[figure["anchor"]]} for figure in figures],
    })
    export_args = [*sources, "--seed", seed, "--margin-mm", margin, "--check-seeds", checked,
                   "--size-factor", size, "--density", density]
    if args.prepare_only:
        export_args.append("--check-only")
    _run("export.py", sys.executable, export_args, ROOT)
    print(f"Per-page TXT: {work}", flush=True)
    if not args.prepare_only:
        print(f"PDF: {output / 'pages.pdf'}", flush=True)
    return 0


def main():
    runtime.utf8_streams()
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
        cli.error("--reference and --reference-text must be supplied together.")
    if args.pages is not None and not 0 <= args.pages <= 10000:
        cli.error("--pages must be between 0 (automatic) and 10000.")
    if args.check_seeds is not None and not 0 <= args.check_seeds <= 20:
        cli.error("--check-seeds must be between 0 and 20.")
    if args.margin_mm is not None and not 5 <= args.margin_mm <= 15:
        cli.error("--margin-mm must be between 5 and 15.")
    if args.min_size_factor is not None and not .76 <= args.min_size_factor <= 1:
        cli.error("--min-size-factor must be between .76 and 1.")
    try:
        if args.input:
            if not args.input.is_file() or args.input.suffix.lower() != ".pdf":
                raise ValueError("Pass an existing .pdf file as --input.")
            work = _new_job(args.input)
        else:
            work = args.resume.resolve() / "work"
            if not (work / "pdf-job.json").is_file():
                raise ValueError("--resume must name a job directory containing work/pdf-job.json.")
        print(f"Job: {work.parent}", flush=True)
        with _lock(work):
            return _process(work, args)
    except (OSError, ValueError, RuntimeError, subprocess.CalledProcessError) as error:
        print(f"ERROR: {error}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
