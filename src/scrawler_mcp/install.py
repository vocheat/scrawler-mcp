"""Install or verify Scrawler and its local MCP server.

Provide Git, Node.js, npm and uv on PATH. The installer prepares two
Python environments, the pinned model, its weights and MathJax. Use
--check-only to verify an installation without changing it. See
docs/setup.md for the model and weight terms.

Copyright 2026 Scrawler MCP contributors.
"""

import argparse
import asyncio
import json
import os
import secrets
import shutil
import stat
import sys
from collections.abc import Callable, Mapping
from pathlib import Path
from typing import TypedDict, Unpack

from scrawler_mcp import process, runtime

MODEL_URL = "https://github.com/Levos06/Scrawler-open.git"
MODEL_COMMIT = "ed97ff135c8aee81236265cba5a3ec783ee60fab"
WEIGHTS_URL = "https://huggingface.co/levossadtchi/Scrawler-open"
PROGRAMS = ("git", "node", "npm", "uv")  # looked up in this order
RECORDED = (
    "uv",
    "node",
)  # started at run time without the shell PATH, so their location is kept
XET = "HF_HUB_DISABLE_XET"

CHECK_VENV = (
    "import os, sys; sys.exit(0 if sys.version_info[:2] == (3, 12) and "
    "sys.prefix != sys.base_prefix "
    "and os.path.samefile(sys.prefix, sys.argv[1]) else 1)"
)
MODEL_MODULES = (
    "import torch, numpy, PIL, huggingface_hub, scrawler_mcp.source"
)
TORCH_BUILD = MODEL_MODULES + (
    "; import json; print(json.dumps(dict(torch_version=torch.__version__, "
    "cuda_available=torch.cuda.is_available(), cuda_build=torch.version.cuda, "
    "mps_available=torch.backends.mps.is_available())))"
)
CHECK_WEIGHTS = """
from pathlib import Path
import runpy
import sys

downloader = Path(sys.argv[1])
manifest = runpy.run_path(str(downloader))
for name in manifest['WRITER'] + manifest['SITE']:
    path = downloader.parent / name
    if not path.is_file() or path.stat().st_size == 0:
        print(path)
"""
CHECK_MATHJAX = "require(process.argv[1]);"
CHECK_MCP = "import scrawler_mcp.mcp_server"
CHECK_EXPORT = "import scrawler_mcp.render.export"


class InstallError(Exception):
    """A failure reported as one line, without a traceback."""


class NotStartedError(InstallError):
    """A program could not be started at all."""


def say(message: str) -> None:
    """Send progress and warnings to stderr."""
    runtime.write_line(message, error=True)


def run(
    command: process.Command, **options: Unpack[process.RunOptions]
) -> process.CompletedProcess:
    """Start a program from the checkout without a shell.

    Returns:
        The exit status and captured output.

    """
    options["cwd"] = runtime.ROOT
    return process.run([os.fspath(part) for part in command], **options)


def step(
    command: process.Command, failure: str, env: dict[str, str] | None = None
) -> None:
    """Send progress to stderr while installing dependencies.

    Raises:
        InstallError: The program exited unsuccessfully.
        NotStartedError: The program could not start.

    """
    try:
        code = run(command, stdout=sys.stderr, env=env).returncode
    except (OSError, ValueError) as error:
        msg = f"{failure} ({error})."
        raise NotStartedError(msg) from error
    if code != 0:
        msg = f"{failure} (exit {code})."
        raise InstallError(msg)


def succeeded(command: process.Command) -> bool:
    """Run a quiet availability probe.

    Returns:
        True if the program started and exited successfully.

    """
    try:
        return (
            run(
                command,
                stdout=asyncio.subprocess.DEVNULL,
                stderr=asyncio.subprocess.DEVNULL,
            ).returncode
            == 0
        )
    except (OSError, ValueError):
        return False


def output(command: process.Command, failure: str) -> str:
    """Read UTF-8 output from a successful probe.

    Returns:
        The complete standard output.

    Raises:
        InstallError: The probe exited unsuccessfully.
        NotStartedError: The program could not start.

    """
    try:
        completed = run(command, stdout=asyncio.subprocess.PIPE)
    except (OSError, ValueError) as error:
        msg = f"{failure} ({error})."
        raise NotStartedError(msg) from error
    if completed.returncode != 0:
        msg = f"{failure} (exit {completed.returncode})."
        raise InstallError(msg)
    return completed.stdout


def find_programs(
    record: Path,
) -> tuple[dict[str, Path], list[tuple[str, Path]]]:
    """Locate git, Node.js, npm and uv for this checkout.

    Returns:
        Available executables and obsolete recorded paths.

    Raises:
        InstallError: A required program cannot be found.

    """
    recorded = runtime.installed_tools(record)
    programs: dict[str, Path] = {}
    gone: list[tuple[str, Path]] = []
    for name in PROGRAMS:
        found = runtime.tool_path(name, record)
        if found is None:
            msg = (
                f"Required command '{name}' was not found in PATH. "
                "See docs/setup.md, then open a new terminal window."
            )
            raise InstallError(msg)
        programs[name] = Path(found).absolute()
        if (
            name in RECORDED
            and name in recorded
            and not runtime.usable(recorded[name])
        ):
            gone.append((name, recorded[name]))
    return programs, gone


def write_record(
    record: Path, model_commit: str, tools: dict[str, Path]
) -> None:
    """Record absolute paths to uv and node for later runs."""
    document = {
        "model_commit": model_commit,
        "tools": {name: str(path) for name, path in tools.items()},
    }
    record.write_text(json.dumps(document, indent=2), encoding="utf-8")


def remove_staging(staging: Path, project: Path) -> bool:
    """Remove an incomplete clone directly under the project.

    Returns:
        Whether a real staging directory was removed.

    """
    try:
        if (
            staging.is_symlink()
            or staging.is_junction()
            or not staging.is_dir()
        ):
            return False
        if not Path(staging.parent).samefile(project):
            return False
        shutil.rmtree(staging, onexc=make_writable)
    except OSError:
        return False
    return True


def make_writable(
    function: Callable[[str], object], path: str, _error: BaseException
) -> None:
    """Make read-only Git objects writable before removal."""
    Path(path).chmod(stat.S_IWRITE)
    function(path)


def clone_model(git: Path, model: Path, commit: str) -> None:
    """Publish the pinned model checkout after a successful clone.

    Raises:
        InstallError: The checkout could not be published.

    """
    staging = model.parent / f".scrawler-model-{secrets.token_hex(16)}"
    try:
        step(
            [git, "clone", "--no-checkout", MODEL_URL, staging],
            "Could not clone Scrawler-open",
        )
        step(
            [git, "-C", staging, "checkout", "--detach", commit],
            f"Could not check out Scrawler-open at {commit}",
        )
        try:
            staging.rename(model)
        except OSError as error:
            msg = (
                f"Could not publish Scrawler-open at '{model}' "
                f"({error.strerror or error})."
            )
            raise InstallError(msg) from error
    finally:
        if not remove_staging(staging, model.parent) and staging.exists():
            say(f"WARNING: '{staging}' was left behind. Remove it yourself.")


def local_python(environment: Path, uv: Path, *, check_only: bool) -> Path:
    """Find or create a Python 3.12 virtual environment.

    Returns:
        The verified interpreter path.

    Raises:
        InstallError: The environment is missing or unusable.

    """
    python = runtime.environment_python(environment)
    if not environment.exists():
        if check_only:
            msg = (
                f"Python environment is missing at '{environment}'. Run "
                "install.py."
            )
            raise InstallError(msg)
        step(
            [uv, "venv", "--python", "3.12", "--managed-python", environment],
            f"Could not create the Python 3.12 environment at '{environment}'",
        )
    if not python.is_file() or not succeeded([
        python,
        "-I",
        "-B",
        "-c",
        CHECK_VENV,
        environment,
    ]):
        msg = (
            f"The existing path '{environment}' is not a usable Python 3.12 "
            "virtual environment. "
            "Move it aside and rerun install.py."
        )
        raise InstallError(msg)
    return python


def torch_build(model_python: str | Path) -> dict[str, object]:
    """Query the installed PyTorch build.

    Returns:
        Version and accelerator details.

    Raises:
        InstallError: The probe did not return valid build information.

    """
    text = output(
        [model_python, "-I", "-B", "-c", TORCH_BUILD],
        "Could not load Scrawler-open Python dependencies. See docs/setup.md",
    )
    keys = ("torch_version", "cuda_available", "cuda_build", "mps_available")
    try:
        return {
            key: json.loads(text.strip().splitlines()[-1])[key] for key in keys
        }
    except (IndexError, KeyError, TypeError, ValueError) as error:
        msg = (
            "Could not read the PyTorch build information. See "
            f"docs/setup.md ({error})."
        )
        raise InstallError(msg) from error


def parse_missing_weights(text: str) -> list[str]:
    """Split a weight probe into file names.

    Returns:
        Nonempty paths in probe order.

    """
    return [line.strip() for line in text.splitlines() if line.strip()]


def missing_weights(
    model_python: str | Path, downloader: Path, failure: str
) -> list[str]:
    """Check the upstream weight manifest.

    Returns:
        Missing and empty files.

    """
    # -X utf8 keeps the printed paths readable on any platform code
    # page.
    command = [
        model_python,
        "-I",
        "-B",
        "-X",
        "utf8",
        "-c",
        CHECK_WEIGHTS,
        downloader,
    ]
    return parse_missing_weights(output(command, failure))


def download_environment(environ: Mapping[str, str]) -> dict[str, str] | None:
    """Disable Xet unless the caller configured it.

    Returns:
        An environment override or None to inherit the current one.

    """
    if XET in environ:
        return None
    return {**environ, XET: "1"}


def mathjax_check(node: Path, mathjax: Path) -> list[str | Path]:
    """Prepare a local MathJax import probe.

    Returns:
        Node.js arguments for the installed module.

    """
    return [
        node,
        "-e",
        CHECK_MATHJAX,
        mathjax / "node_modules/mathjax-full/js/mathjax.js",
    ]


def batch_fallback(command: process.Command, node: Path) -> list[str] | None:
    """Handle Windows npm shims that reject command arguments.

    Returns:
        A direct Node.js command or None if unavailable.

    """
    program = Path(os.fspath(command[0]))
    if program.suffix.lower() not in {".cmd", ".bat"}:
        return None
    script = program.parent / "node_modules/npm/bin/npm-cli.js"
    return (
        [str(node), str(script), *map(str, command[1:])]
        if script.is_file()
        else None
    )


class _Client(TypedDict):
    command: str
    args: list[str]
    working_directory: str


class _Installation(TypedDict):
    status: str
    model_commit: str
    weights_terms: str
    torch_version: object
    cuda_available: object
    cuda_build: object
    mps_available: object
    tools: dict[str, str]
    mcp: _Client


def result_document(
    build: Mapping[str, object],
    tools: dict[str, Path],
    mcp_python: Path,
    server: Path,
) -> _Installation:
    """Collect installation details for the MCP client.

    Returns:
        The JSON-compatible installation record.

    """
    return {
        "status": "ready",
        "model_commit": MODEL_COMMIT,
        "weights_terms": WEIGHTS_URL,
        "torch_version": build["torch_version"],
        "cuda_available": build["cuda_available"],
        "cuda_build": build["cuda_build"],
        "mps_available": build["mps_available"],
        "tools": {name: str(path) for name, path in tools.items()},
        "mcp": {
            "command": str(mcp_python),
            "args": [str(server)],
            "working_directory": str(runtime.ROOT),
        },
    }


def summary(result: _Installation) -> str:
    """Format installation and MCP registration instructions.

    Returns:
        A terminal summary including the weight terms.

    """
    mcp = result["mcp"]
    return "\n".join([
        (
            f"Scrawler is ready. PyTorch {result['torch_version']}, CUDA "
            f"available {result['cuda_available']}, "
            f"MPS available {result['mps_available']}."
        ),
        f"Scrawler-open weight terms: {result['weights_terms']}",
        (
            "Register a local stdio MCP server in your MCP client using "
            "this command:"
        ),
        f'"{mcp["command"]}" "{mcp["args"][0]}"',
    ])


def _checkout(model: Path, git: Path, args: argparse.Namespace) -> None:
    if not model.exists():
        if args.check_only:
            msg = f"Scrawler-open is missing at '{model}'. Run install.py."
            raise InstallError(msg)
        clone_model(git, model, MODEL_COMMIT)
    if not (model / ".git").exists():
        msg = (
            f"Expected a Scrawler-open checkout at '{model}'. "
            "Move the existing path aside before installing."
        )
        raise InstallError(msg)
    installed = output(
        [git, "-C", model, "rev-parse", "--verify", "HEAD"],
        f"Could not read the Scrawler-open version at '{model}'",
    ).strip()
    if installed != MODEL_COMMIT:
        msg = (
            f"Scrawler-open at '{model}' is at {installed}. Expected "
            f"{MODEL_COMMIT}. "
            "Move the existing checkout aside or select the expected commit "
            "yourself."
        )
        raise InstallError(msg)


def _install_model(
    model: Path, model_python: Path, uv: Path, args: argparse.Namespace
) -> dict[str, object]:
    model_venv = model / ".venv"
    root = runtime.ROOT
    if not args.check_only and not succeeded([
        model_python,
        "-I",
        "-B",
        "-c",
        MODEL_MODULES,
    ]):
        step(
            [
                uv,
                "pip",
                "install",
                "--python",
                model_python,
                "--torch-backend",
                args.torch_backend,
                "-r",
                model / "requirements.txt",
                "--editable",
                root,
            ],
            "Could not install Scrawler-open Python dependencies",
        )
    build = torch_build(model_python)
    if args.torch_backend == "cpu" and build["cuda_build"]:
        msg = (
            "The existing model environment uses a CUDA build of PyTorch. "
            "For a CPU-only build, "
            f"move '{model_venv}' aside and rerun with --torch-backend cpu."
        )
        raise InstallError(msg)

    return build


def _weights(
    model: Path, model_python: Path, args: argparse.Namespace
) -> None:
    downloader = model / "download_weights.py"
    missing = missing_weights(
        model_python, downloader, "Could not check Scrawler-open weight files"
    )
    if missing and not args.check_only:
        say(
            "Downloading noncommercial Scrawler-open weights. Terms: "
            f"{WEIGHTS_URL}"
        )
        step(
            [model_python, "-B", "-X", "utf8", downloader, "--site"],
            "Could not download Scrawler-open weights",
            env=download_environment(os.environ),
        )
        missing = missing_weights(
            model_python,
            downloader,
            "Could not check downloaded Scrawler-open weight files",
        )
    if missing:
        msg = (
            "Required weight files are missing or empty: "
            f"{', '.join(missing)}. "
            "Run install.py to download them."
        )
        raise InstallError(msg)


def _mathjax(
    model: Path, node: Path, npm: Path, args: argparse.Namespace
) -> None:
    mathjax = model / "tools/mathjax"
    check = mathjax_check(node, mathjax)
    if not args.check_only and not succeeded(check):
        try:
            step([npm, "--prefix", mathjax, "ci"], "Could not install MathJax")
        except NotStartedError:
            alternative = batch_fallback(
                [npm, "--prefix", mathjax, "ci"], node
            )
            if alternative is None:
                raise
            step(alternative, "Could not install MathJax")
    output(check, "MathJax is unavailable. Run install.py to install it")


def _programs(record: Path, args: argparse.Namespace) -> dict[str, Path]:
    programs, gone = find_programs(record)
    for name, path in gone:
        advice = (
            f"Run install.py to update '{record}'."
            if args.check_only
            else f"'{programs[name]}' from PATH is used and recorded instead."
        )
        say(f"WARNING: the recorded {name} at '{path}' is gone. {advice}")
    return programs


def install(args: argparse.Namespace) -> _Installation:
    """Install or verify the model, dependencies and MCP server.

    Returns:
        The verified environment and client settings.

    Raises:
        InstallError: A required component is missing or incompatible.

    """
    tools_folder, root = runtime.ROOT / "tools/scrawler", runtime.ROOT
    server, model, record = (
        tools_folder / "mcp_server.py",
        root / "model",
        runtime.INSTALL_RECORD,
    )
    model_venv, mcp_venv = model / ".venv", tools_folder / "mcp/.venv"
    if not server.is_file():
        msg = (
            f"MCP server is missing at '{server}'. Use a complete checkout "
            "of the Scrawler pipeline."
        )
        raise InstallError(msg)
    programs = _programs(record, args)
    uv = programs["uv"]

    _checkout(model, programs["git"], args)
    model_python = local_python(model_venv, uv, check_only=args.check_only)
    mcp_python = local_python(mcp_venv, uv, check_only=args.check_only)
    build = _install_model(model, model_python, uv, args)
    _weights(model, model_python, args)
    _mathjax(model, programs["node"], programs["npm"], args)
    if not args.check_only:
        step(
            [
                uv,
                "pip",
                "install",
                "--python",
                mcp_python,
                "--editable",
                f"{root}[mcp]",
            ],
            "Could not install MCP server dependencies",
        )
        step(
            [uv, *runtime.EXPORT, "python", "-c", CHECK_EXPORT],
            "Could not prepare PDF export dependencies",
        )
    output(
        [mcp_python, "-I", "-B", "-c", CHECK_MCP],
        (
            "Could not load MCP server dependencies. Run install.py to "
            "install them"
        ),
    )

    tools = {name: programs[name] for name in RECORDED}
    if not args.check_only:
        write_record(record, MODEL_COMMIT, tools)
    return result_document(build, tools, mcp_python, server)


def parse_arguments(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse installation options.

    Returns:
        Backend, verification mode and output format.

    """
    cli = argparse.ArgumentParser(
        prog="install.py",
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    cli.add_argument(
        "--torch-backend",
        choices=("auto", "cpu"),
        default="auto",
        help="let uv select a PyTorch build, or install a CPU-only build; "
        "an existing working PyTorch installation is retained",
    )
    cli.add_argument(
        "--check-only",
        action="store_true",
        help=(
            "verify the model, Python environments, weights and MathJax "
            "without installing"
        ),
    )
    cli.add_argument(
        "--json",
        action="store_true",
        help="write one JSON result to stdout; progress goes to stderr",
    )
    return cli.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    """Install Scrawler and print the requested report.

    Returns:
        Zero on success, 1 on failure or 130 on interruption.

    """
    args = parse_arguments(argv)
    runtime.utf8_streams()
    try:
        result = install(args)
    except (InstallError, OSError) as error:
        return runtime.report(error, 1)
    except KeyboardInterrupt:
        return 130
    runtime.write_line(
        json.dumps(result, indent=2) if args.json else summary(result)
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
