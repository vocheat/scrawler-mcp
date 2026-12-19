"""Generate handwritten A4 pages from the TXT files in a work folder.

The model worker writes the strokes. A separate uv environment
checks the layout and writes a new output directory beside work.

Copyright 2026 Scrawler MCP contributors.
"""

import argparse
import json
import os
import sys
from collections.abc import Mapping, Sequence
from contextlib import suppress
from pathlib import Path
from tempfile import TemporaryDirectory

from scrawler_mcp import process, runtime

ROOT = runtime.ROOT
PERSONAL = (
    "references/my_line.npy",
    "references/my_line.txt",
)  # the writer's own handwriting
PUBLIC = (
    "model/examples/ref_hwr200.npy",
    "model/examples/ref_hwr200.json",
)  # the upstream sample


class StageError(RuntimeError):
    """Propagate a failed stage's exit code to the caller."""

    def __init__(self, message: str, code: int) -> None:
        """Preserve the child status and map signals to exit code 1."""
        super().__init__(message)
        self.returncode = code
        self.code = (
            code if code > 0 else 1
        )  # a negative code is a signal on POSIX


def install_record() -> Path:
    """Locate the installation record.

    Returns:
        The path under the current checkout.

    """
    return ROOT / ".scrawler-install.json"


def resolve_input(items: Sequence[str | Path]) -> tuple[list[Path], Path]:
    """Check that all inputs belong to one work folder.

    Returns:
        Ordered paths and their work folder.

    Raises:
        FileNotFoundError: A source path is missing.
        ValueError: The inputs span jobs or mix files and folders.

    """
    paths = [Path(item) for item in items]
    if len(paths) == 1 and paths[0].is_dir():
        folder = paths[0].resolve()
        if os.path.normcase(folder.name) != "work":
            msg = (
                "Place the input TXT files in the work folder of a "
                "generation job."
            )
            raise ValueError(msg)
        return [folder], folder
    sources = []
    for original in paths:
        path = original
        if not path.exists():
            msg = f"Source not found: {path}"
            raise FileNotFoundError(msg)
        path = path.resolve()
        if path.is_dir():
            msg = "Pass either one work directory or explicit source files."
            raise ValueError(msg)
        if os.path.normcase(path.parent.name) != "work":
            msg = "Place the input in the work folder of a generation job."
            raise ValueError(msg)
        sources.append(path)
    if len({path.parent for path in sources}) != 1:
        msg = "All source files of one task must be in the same work folder."
        raise ValueError(msg)
    return sources, sources[0].parent


def output_folder(work: Path, *, check_only: bool) -> Path:
    """Locate the output directory without replacing a prior run.

    Returns:
        The directory next to the work folder.

    Raises:
        FileExistsError: An export would overwrite previous results.

    """
    output = work.parent / "output"
    if not check_only and output.exists():
        msg = (
            f"{output} already exists. Move it into work to preserve it "
            "before exporting again."
        )
        raise FileExistsError(msg)
    return output


def model_python() -> str:
    """Locate the model interpreter.

    Returns:
        The platform-specific executable path.

    Raises:
        FileNotFoundError: The model environment is missing.

    """
    python = runtime.environment_python(ROOT / "model/.venv")
    if not python.is_file():
        msg = (
            f"The model environment is missing: {python}. Run install.py; "
            "see docs/setup.md."
        )
        raise FileNotFoundError(msg)
    return str(python)


def uv_path() -> str:
    """Look for uv in the installation record and then on PATH.

    Returns:
        The executable path.

    Raises:
        FileNotFoundError: Neither source provides uv.

    """
    uv = runtime.tool_path("uv", install_record())
    if uv is None:
        msg = "uv was not found. Install it as described in docs/setup.md."
        raise FileNotFoundError(msg)
    return uv


def child_environment() -> dict[str, str]:
    """Prepare UTF-8 output and recorded paths for both stages.

    Returns:
        A copy of the environment for the child process.

    """
    environment = dict(os.environ)
    environment["PATH"] = runtime.search_path(install_record())
    environment["PYTHONUTF8"] = "1"
    return environment


def select_reference(
    reference: str | Path | None, reference_text: str | Path | None
) -> tuple[Path, Path, TemporaryDirectory[str] | None]:
    """Prefer the explicit pair, then personal files, then HWR200.

    Returns:
        The sample, transcript and any temporary directory to clean up.

    Raises:
        FileNotFoundError: No complete sample is available.
        ValueError: The explicit pair or public transcript is
            incomplete.

    """
    if (reference is None) != (reference_text is None):
        msg = "Pass --reference and --reference-text together."
        raise ValueError(msg)
    if reference is not None and reference_text is not None:
        sample, transcription = Path(reference), Path(reference_text)
        for path in (sample, transcription):
            if not path.is_file():
                msg = f"Handwriting reference is missing: {path}"
                raise FileNotFoundError(msg)
        return sample.resolve(), transcription.resolve(), None
    sample, transcription = (ROOT / name for name in PERSONAL)
    if sample.is_file() and transcription.is_file():
        return sample, transcription, None
    sample, metadata = (ROOT / name for name in PUBLIC)
    if not sample.is_file() or not metadata.is_file():
        msg = (
            "No references/my_line.npy and my_line.txt pair and no public "
            "model/examples/ref_hwr200 sample were found. Pass --reference "
            "and --reference-text."
        )
        raise FileNotFoundError(msg)
    document = json.loads(metadata.read_text(encoding="utf-8-sig"))
    text = document.get("text") if isinstance(document, dict) else None
    if not isinstance(text, str) or not text.strip():
        msg = f"The public sample {metadata} has no transcription."
        raise ValueError(msg)
    temporary = TemporaryDirectory(prefix="scrawler-reference-")
    transcription = Path(temporary.name) / "ref_hwr200.txt"
    try:
        transcription.write_bytes(
            text.encode("utf-8")
        )  # no BOM, no newline translation
    except BaseException:
        temporary.cleanup()
        raise
    runtime.write_line(
        (
            "No references/my_line.npy and my_line.txt pair was found: the "
            f"public sample {sample} is used."
        ),
        error=True,
    )
    return sample, transcription, temporary


def decimal(value: float) -> str:
    """Format a decimal argument without a redundant suffix.

    Returns:
        A locale-independent decimal string.

    """
    return repr(float(value)).removesuffix(".0")


def ink_command(
    python: str, sources: list[Path], sample: Path, transcription: Path
) -> list[str]:
    """Build the worker command and identify its parent.

    Returns:
        Arguments for generating or reusing strokes.

    """
    return [
        python,
        "-m",
        "scrawler_mcp.render.ink_worker",
        "--launcher-pid",
        str(os.getpid()),
        *map(str, sources),
        "--ref",
        str(sample),
        "--ref-text",
        str(transcription),
    ]


def export_command(
    uv: str, sources: list[Path], args: argparse.Namespace
) -> list[str]:
    """Build the uv command for layout and export.

    Returns:
        Arguments including the requested seed range.

    """
    command = [
        uv,
        *runtime.EXPORT,
        "python",
        "-m",
        "scrawler_mcp.render.export",
        *map(str, sources),
        "--seed",
        str(args.seed),
        "--margin-mm",
        decimal(args.margin_mm),
        "--check-seeds",
        str(args.check_seeds),
    ]
    if args.check_only:
        command.append("--check-only")
    return command


def stage(
    command: list[str], environment: dict[str, str], failure: str
) -> None:
    """Run a generation stage with inherited output.

    Raises:
        StageError: The command exited unsuccessfully.

    """
    code = process.run(command, env=environment).returncode
    if code:
        msg = f"{failure} ({code})."
        raise StageError(msg, code)


def after_accelerator_crash(
    failure: StageError, environment: Mapping[str, str]
) -> bool:
    """Check whether a signal warrants a CPU retry on macOS.

    Returns:
        True only when the user left device selection automatic.

    """
    return (
        failure.returncode < 0
        and not environment.get("SCRAWLER_DEVICE", "")
        and sys.platform == "darwin"
    )


def parse_arguments(argv: list[str] | None) -> argparse.Namespace:
    """Parse generation options and validate the paper margin.

    Returns:
        The selected sources and rendering settings.

    Raises:
        ValueError: The margin falls outside 5 to 15 mm.

    """
    cli = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    cli.add_argument(
        "--input",
        nargs="+",
        required=True,
        metavar="PATH",
        help=(
            "one work folder, or source files that all lie in one work folder"
        ),
    )
    cli.add_argument("--seed", type=int, default=42)
    cli.add_argument(
        "--margin-mm",
        type=float,
        default=6,
        help="page margin from 5 to 15 mm",
    )
    cli.add_argument(
        "--check-seeds",
        type=int,
        default=0,
        help="also check this many following seeds without rendering",
    )
    cli.add_argument(
        "--check-only",
        action="store_true",
        help="only lay out the pages and write work/layout-check.json",
    )
    cli.add_argument(
        "--reference",
        metavar="PATH",
        help=(
            "NPY handwriting sample; default references/my_line.npy, else "
            "the public HWR200 sample"
        ),
    )
    cli.add_argument(
        "--reference-text",
        metavar="PATH",
        help="UTF-8 transcription of the sample",
    )
    args = cli.parse_args(argv)
    min_margin, max_margin = 5, 15
    if not min_margin <= args.margin_mm <= max_margin:
        msg = "--margin-mm must be between 5 and 15."
        raise ValueError(msg)
    return args


type Prepared = tuple[list[Path], str, str]


def _prepare(args: argparse.Namespace) -> Prepared:
    sources, work = resolve_input(args.input)
    output_folder(work, check_only=args.check_only)
    python, uv = model_python(), uv_path()
    return sources, python, uv


def _generate(
    args: argparse.Namespace, pair: tuple[Path, Path], prepared: Prepared
) -> None:
    sources, python, uv = prepared
    sample, transcription = pair
    environment = child_environment()
    ink = ink_command(python, sources, sample, transcription)
    try:
        stage(ink, environment, "Handwriting generation failed")
    except StageError as error:
        if not after_accelerator_crash(error, environment):
            raise
        runtime.write_line(
            (
                "The handwriting process was stopped by a signal. One more "
                "attempt on the CPU: SCRAWLER_DEVICE=cpu"
            ),
            error=True,
        )
        environment["SCRAWLER_DEVICE"] = "cpu"
        stage(ink, environment, "Handwriting generation failed")
    stage(
        export_command(
            uv,
            sources,
            args,
        ),
        environment,
        "Layout or export failed",
    )


def main(argv: list[str] | None = None) -> int:
    """Run the handwriting and export stages in sequence.

    Returns:
        Zero on success, 130 on interruption or the failure code.

    """
    runtime.utf8_streams()
    temporary = None
    try:
        args = parse_arguments(argv)
        prepared = _prepare(args)
        sample, transcription, temporary = select_reference(
            args.reference, args.reference_text
        )
        _generate(args, (sample, transcription), prepared)
    except StageError as error:
        return runtime.report(error, error.code)
    except KeyboardInterrupt:
        return 130
    except (OSError, ValueError, RuntimeError) as error:
        return runtime.report(error, 1)
    else:
        return 0
    finally:
        with suppress(OSError):
            if temporary is not None:
                temporary.cleanup()


if __name__ == "__main__":
    sys.exit(main())
