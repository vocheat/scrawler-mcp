"""Generate handwritten A4 pages from marked TXT sources, on any operating system.

    python tools/scrawler/generate.py --input <work folder | file ...> [--seed 42]
        [--margin-mm 6] [--check-seeds 0] [--check-only] [--reference PATH] [--reference-text PATH]
        [--size-factor F --density D] [--server-pid PID]

The handwriting model in model/.venv writes the strokes, then layout and export run under uv.
The input is one folder named work, or source files that all lie in one such folder; the pages
go to the output folder next to it. Only the standard library is imported here, so any
Python 3.12 can start this file. --size-factor and --density keep the scale of an earlier
report instead of choosing it anew. --server-pid names the MCP server that started this
process: the handwriting process exits together with it (POSIX).
"""

import argparse
from contextlib import suppress
import json
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory

import runtime

ROOT = runtime.ROOT
TOOLS = Path(__file__).resolve().parent
PERSONAL = ("references/my_line.npy", "references/my_line.txt")  # the writer's own handwriting
PUBLIC = ("model/examples/ref_hwr200.npy", "model/examples/ref_hwr200.json")  # the upstream sample


class StageFailure(RuntimeError):
    """A child stage failed; its exit code becomes the exit code of this process."""

    def __init__(self, message, code):
        super().__init__(message)
        self.returncode = code
        self.code = code if code > 0 else 1  # a negative code is a signal on POSIX


def install_record():
    """Where install.py noted the programs started at run time."""
    return ROOT / ".scrawler-install.json"


def resolve_input(items):
    """One work directory, or explicit files in one work folder -> (sources, the work folder)."""
    paths = [Path(item) for item in items]
    if len(paths) == 1 and paths[0].is_dir():
        folder = paths[0].resolve()
        if os.path.normcase(folder.name) != "work":
            raise ValueError("Place the input TXT files in the work folder of a generation job.")
        return [folder], folder
    sources = []
    for path in paths:
        if not path.exists():
            raise FileNotFoundError(f"Source not found: {path}")
        path = path.resolve()
        if path.is_dir():
            raise ValueError("Pass either one work directory or explicit source files.")
        if os.path.normcase(path.parent.name) != "work":
            raise ValueError("Place the input in the work folder of a generation job.")
        sources.append(path)
    if len({path.parent for path in sources}) != 1:
        raise ValueError("All source files of one task must be in the same work folder.")
    return sources, sources[0].parent


def output_folder(work, check_only):
    """The folder export.py publishes to. An existing one is kept unless nothing is exported."""
    output = work.parent / "output"
    if not check_only and output.exists():
        raise FileExistsError(f"{output} already exists. Move it into work to preserve it before exporting again.")
    return output


def model_python():
    """The interpreter of model/.venv on this operating system."""
    python = runtime.environment_python(ROOT / "model/.venv")
    if not python.is_file():
        raise FileNotFoundError(f"The model environment is missing: {python}. Run install.py; see INSTALL.md.")
    return str(python)


def uv_path():
    """uv at its recorded location, else wherever PATH has it."""
    uv = runtime.tool_path("uv", install_record())
    if uv is None:
        raise FileNotFoundError("uv was not found. Install it as described in INSTALL.md.")
    return uv


def child_environment():
    """A copy of this environment for both stages: UTF-8 Python, recorded programs first on PATH."""
    environment = dict(os.environ)
    environment["PATH"] = runtime.search_path(install_record())
    environment["PYTHONUTF8"] = "1"
    return environment


def select_reference(reference, reference_text):
    """-> (the NPY sample, a file with its transcription, a TemporaryDirectory to clean up or None).

    An explicit pair is used as given. Otherwise the personal references/my_line.* pair is
    taken when complete, else the public HWR200 sample with its transcription copied to a
    temporary file; one line on stderr says so.
    """
    if (reference is None) != (reference_text is None):
        raise ValueError("Pass --reference and --reference-text together.")
    if reference is not None:
        sample, transcription = Path(reference), Path(reference_text)
        for path in (sample, transcription):
            if not path.is_file():
                raise FileNotFoundError(f"Handwriting reference is missing: {path}")
        return sample.resolve(), transcription.resolve(), None
    sample, transcription = (ROOT / name for name in PERSONAL)
    if sample.is_file() and transcription.is_file():
        return sample, transcription, None
    sample, metadata = (ROOT / name for name in PUBLIC)
    if not sample.is_file() or not metadata.is_file():
        raise FileNotFoundError("No references/my_line.npy and my_line.txt pair and no public "
                                "model/examples/ref_hwr200 sample were found. Pass --reference and --reference-text.")
    document = json.loads(metadata.read_text(encoding="utf-8-sig"))
    text = document.get("text") if isinstance(document, dict) else None
    if not isinstance(text, str) or not text.strip():
        raise ValueError(f"The public sample {metadata} has no transcription.")
    temporary = TemporaryDirectory(prefix="scrawler-reference-")
    transcription = Path(temporary.name) / "ref_hwr200.txt"
    try:
        transcription.write_bytes(text.encode("utf-8"))  # no BOM, no newline translation
    except BaseException:
        temporary.cleanup()
        raise
    print(f"No references/my_line.npy and my_line.txt pair was found: the public sample {sample} is used.",
          file=sys.stderr)
    return sample, transcription, temporary


def decimal(value):
    """A decimal number for the command line in every locale: 6, 7.5."""
    return repr(float(value)).removesuffix(".0")


def ink_command(python, sources, sample, transcription, server_pid=None):
    """The handwriting stage. The worker exits together with this process and, when named, the server."""
    return [python, str(TOOLS / "ink_worker.py"), "--launcher-pid", str(os.getpid()),
            *(["--server-pid", str(server_pid)] if server_pid is not None else []),
            *map(str, sources), "--ref", str(sample), "--ref-text", str(transcription)]


def export_command(uv, sources, seed, margin, check_seeds, check_only, scale=None):
    """The layout and export stage under uv. --check-only writes only work/layout-check.json.

    scale, the size factor and density of an earlier report, keeps that layout scale.
    """
    command = [uv, *runtime.EXPORT, str(TOOLS / "export.py"), *map(str, sources),
               "--seed", str(seed), "--margin-mm", decimal(margin), "--check-seeds", str(check_seeds)]
    if scale is not None:
        command += ["--size-factor", decimal(scale[0]), "--density", decimal(scale[1])]
    if check_only:
        command.append("--check-only")
    return command


def stage(command, environment, failure):
    """Run a child with the output of this process. A non-zero exit ends the generation."""
    code = subprocess.run(command, env=environment).returncode
    if code:
        raise StageFailure(f"{failure} ({code}).", code)


def after_accelerator_crash(failure: StageFailure, environment: dict) -> bool:
    """Whether the handwriting process was killed by a signal where the Metal accelerator is the likely cause.

    On Apple Silicon the Metal accelerator aborts the process in some virtual machines, for example
    on a hosted macOS runner. A device chosen by the user is respected; the automatic choice is
    replaced by the CPU once.
    """
    return failure.returncode < 0 and not environment.get("SCRAWLER_DEVICE") and sys.platform == "darwin"


def parse_arguments(argv):
    """The command line; the margin must be within 5 to 15 mm."""
    cli = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    cli.add_argument("--input", nargs="+", required=True, metavar="PATH",
                     help="one work folder, or source files that all lie in one work folder")
    cli.add_argument("--seed", type=int, default=42)
    cli.add_argument("--margin-mm", type=float, default=6, help="page margin from 5 to 15 mm")
    cli.add_argument("--check-seeds", type=int, default=0,
                     help="also check this many following seeds without rendering")
    cli.add_argument("--check-only", action="store_true",
                     help="only lay out the pages and write work/layout-check.json")
    cli.add_argument("--reference", metavar="PATH",
                     help="NPY handwriting sample; default references/my_line.npy, else the public HWR200 sample")
    cli.add_argument("--reference-text", metavar="PATH", help="UTF-8 transcription of the sample")
    cli.add_argument("--size-factor", type=float,
                     help="keep this size factor of an earlier report; needs --density")
    cli.add_argument("--density", type=float, help="keep this density of an earlier report; needs --size-factor")
    cli.add_argument("--server-pid", type=int,
                     help="PID of the MCP server that started this process (POSIX: the handwriting exits with it)")
    args = cli.parse_args(argv)
    if not 5 <= args.margin_mm <= 15:
        raise ValueError("--margin-mm must be between 5 and 15.")
    if (args.size_factor is None) != (args.density is None):
        raise ValueError("Pass --size-factor and --density together.")
    if args.server_pid is not None and args.server_pid < 1:
        raise ValueError("--server-pid must be a process ID.")
    return args


def main(argv=None) -> int:
    """-> 0, 1 for an expected error, 130 after Ctrl+C, or the exit code of a failed stage."""
    runtime.utf8_streams()
    temporary = None
    try:
        args = parse_arguments(argv)
        sources, work = resolve_input(args.input)
        output_folder(work, args.check_only)
        python, uv = model_python(), uv_path()
        sample, transcription, temporary = select_reference(args.reference, args.reference_text)
        environment = child_environment()
        scale = None if args.size_factor is None else (args.size_factor, args.density)
        ink = ink_command(python, sources, sample, transcription, args.server_pid)
        try:
            stage(ink, environment, "Handwriting generation failed")
        except StageFailure as error:
            if not after_accelerator_crash(error, environment):
                raise
            print("The handwriting process was stopped by a signal. One more attempt on the CPU: SCRAWLER_DEVICE=cpu",
                  file=sys.stderr)
            environment["SCRAWLER_DEVICE"] = "cpu"
            stage(ink, environment, "Handwriting generation failed")
        stage(export_command(uv, sources, args.seed, args.margin_mm, args.check_seeds, args.check_only, scale),
              environment, "Layout or export failed")
        return 0
    except StageFailure as error:
        return runtime.report(error, error.code)
    except KeyboardInterrupt:
        return 130
    except (OSError, ValueError, RuntimeError) as error:
        return runtime.report(error, 1)
    finally:
        with suppress(OSError):
            if temporary is not None:
                temporary.cleanup()


if __name__ == "__main__":
    sys.exit(main())
