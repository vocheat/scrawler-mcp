"""Install Scrawler and its local MCP server on Windows, macOS or Linux.

    uv run --no-project --python 3.12 tools/scrawler/install.py [--torch-backend auto|cpu] [--check-only] [--json]

Git, Node.js LTS with npm and uv must be on PATH; Python 3.12 comes from uv. The pinned
Scrawler-open checkout, two Python 3.12 environments, the weights of a pinned revision, MathJax and the MCP
server dependencies are installed and verified, or only verified with --check-only. --json writes one
JSON result to stdout while all progress goes to stderr. See INSTALL.md for the model and
weight terms. Only the standard library is imported, so the Python 3.12 supplied by uv can
start this file.
"""

import argparse
import json
import os
from pathlib import Path
import secrets
import shutil
import stat
import subprocess
import sys

# A check leaves nothing on disk, not even a refreshed bytecode cache.
sys.dont_write_bytecode = True

import runtime  # noqa: E402

MODEL_URL = "https://github.com/Levos06/Scrawler-open.git"
MODEL_COMMIT = "ed97ff135c8aee81236265cba5a3ec783ee60fab"
WEIGHTS_URL = "https://huggingface.co/levossadtchi/Scrawler-open"
# A commit hash of the weights, the state the pipeline is verified with. The Hub compares every file with it, so
# only what differs from an earlier state is transferred when this value changes.
WEIGHTS_REVISION = "877ff5905a1d6fe4e2097d78c97046040ee15eae"
PROGRAMS = ("git", "node", "npm", "uv")  # looked up in this order
RECORDED = ("uv", "node")  # started at run time without the shell PATH, so their location is kept
XET = "HF_HUB_DISABLE_XET"

CHECK_VENV = ("import os, sys; sys.exit(0 if sys.version_info[:2] == (3, 12) and sys.prefix != sys.base_prefix "
              "and os.path.samefile(sys.prefix, sys.argv[1]) else 1)")
MODEL_MODULES = "import torch, numpy, PIL, huggingface_hub"
TORCH_BUILD = MODEL_MODULES + ("; import json; print(json.dumps(dict(torch_version=torch.__version__, "
                               "cuda_available=torch.cuda.is_available(), cuda_build=torch.version.cuda, "
                               "mps_available=torch.backends.mps.is_available())))")
CHECK_WEIGHTS_SCRIPT = Path(__file__).resolve().with_name("check_weights.py")
FETCH_WEIGHTS_SCRIPT = Path(__file__).resolve().with_name("fetch_weights.py")
CHECK_MATHJAX = "require(process.argv[1]);"
CHECK_MCP = "from mcp.server.fastmcp import FastMCP; from PIL import Image"
CHECK_EXPORT = "import pymupdf, PIL"


class InstallError(Exception):
    """A failure reported as one line, without a traceback."""


class NotStarted(InstallError):
    """A program could not be started at all."""


def say(message: str) -> None:
    """Progress and warnings go to stderr, so stdout carries only the result."""
    print(message, file=sys.stderr, flush=True)


def run(command: list, **options) -> subprocess.CompletedProcess:
    """A child started from the project root with an argument list, never through a shell."""
    return subprocess.run([os.fspath(part) for part in command], cwd=runtime.ROOT, **options)


def step(command: list, failure: str, env: dict | None = None) -> None:
    """Run an installation step with its output on stderr. A non-zero exit is an error."""
    try:
        code = run(command, stdout=sys.stderr, env=env).returncode
    except (OSError, ValueError) as error:
        raise NotStarted(f"{failure} ({error}).") from error
    if code != 0:
        raise InstallError(f"{failure} (exit {code}).")


def succeeded(command: list) -> bool:
    """Whether a probe exits 0. Its output, and a program that cannot be started, count as failure."""
    try:
        return run(command, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL).returncode == 0
    except (OSError, ValueError):
        return False


def output(command: list, failure: str) -> str:
    """The UTF-8 text a probe prints; its diagnostics stay on stderr. An error names the failed probe."""
    try:
        completed = run(command, stdout=subprocess.PIPE, encoding="utf-8", errors="replace")
    except (OSError, ValueError) as error:
        raise NotStarted(f"{failure} ({error}).") from error
    if completed.returncode != 0:
        raise InstallError(f"{failure} (exit {completed.returncode}).")
    return completed.stdout


def find_programs(record: Path) -> tuple[dict[str, Path], list[tuple[str, Path]]]:
    """Locate git, node, npm and uv. -> ({name: absolute path}, [(name, recorded path)] of programs that are gone).

    uv and node are taken where install.py recorded them, since that is what the server uses
    when a desktop MCP client starts it without the shell PATH; PATH serves otherwise.
    """
    recorded = runtime.installed_tools(record)
    programs, gone = {}, []
    for name in PROGRAMS:
        found = runtime.tool_path(name, record)
        if found is None:
            raise InstallError(f"Required command '{name}' was not found in PATH. "
                               "See INSTALL.md, then open a new terminal window.")
        programs[name] = Path(os.path.abspath(found))
        if name in RECORDED and name in recorded and not runtime.usable(recorded[name]):
            gone.append((name, recorded[name]))
    return programs, gone


def write_record(record: Path, model_commit: str, weights_revision: str, tools: dict[str, Path]) -> None:
    """Remember what was installed: the Scrawler-open commit, the weights revision and {name: absolute path} of
    uv and node."""
    document = {"model_commit": model_commit, "weights_revision": weights_revision,
                "tools": {name: str(path) for name, path in tools.items()}}
    record.write_text(json.dumps(document, indent=2), encoding="utf-8")


def recorded_weights_revision(record: Path) -> str | None:
    """The revision of the weights as an earlier run recorded it; None without a record, as before it was kept."""
    revision = runtime.read_record(record).get("weights_revision")
    return revision if isinstance(revision, str) and revision else None


def remove_staging(staging: Path, project: Path) -> bool:
    """Delete an incomplete clone. Only a real folder directly inside the project is removed. -> whether it was."""
    try:
        if staging.is_symlink() or staging.is_junction() or not staging.is_dir():
            return False
        if not os.path.samefile(staging.parent, project):
            return False
        shutil.rmtree(staging, onexc=make_writable)
    except OSError:
        return False
    return True


def make_writable(function, path: str, error: OSError) -> None:
    """Git keeps its object files read-only; they are made writable and removed."""
    os.chmod(path, stat.S_IWRITE)
    function(path)


def clone_model(git: Path, model: Path, commit: str) -> None:
    """Fetch the pinned checkout through a staging folder; it becomes model/ only when it is complete."""
    staging = model.parent / f".scrawler-model-{secrets.token_hex(16)}"
    try:
        step([git, "clone", "--no-checkout", MODEL_URL, staging], "Could not clone Scrawler-open")
        step([git, "-C", staging, "checkout", "--detach", commit],
             f"Could not check out Scrawler-open at {commit}")
        try:
            staging.rename(model)
        except OSError as error:
            raise InstallError(f"Could not publish Scrawler-open at '{model}' ({error.strerror or error}).") from error
    finally:
        if not remove_staging(staging, model.parent) and staging.exists():
            say(f"WARNING: '{staging}' was left behind. Remove it yourself.")


def local_python(environment: Path, uv: Path, check_only: bool) -> Path:
    """The interpreter of the Python 3.12 environment at the folder, created unless only checking."""
    python = runtime.environment_python(environment)
    if not environment.exists():
        if check_only:
            raise InstallError(f"Python environment is missing at '{environment}'. Run install.py.")
        step([uv, "venv", "--python", "3.12", "--managed-python", environment],
             f"Could not create the Python 3.12 environment at '{environment}'")
    if not python.is_file() or not succeeded([python, "-I", "-B", "-c", CHECK_VENV, environment]):
        raise InstallError(f"The existing path '{environment}' is not a usable Python 3.12 virtual environment. "
                           "Move it aside and rerun install.py.")
    return python


def torch_build(model_python: Path) -> dict:
    """Version, CUDA build and accelerators of the installed PyTorch, read from its probe as JSON."""
    text = output([model_python, "-I", "-B", "-c", TORCH_BUILD],
                  "Could not load Scrawler-open Python dependencies. See INSTALL.md")
    keys = ("torch_version", "cuda_available", "cuda_build", "mps_available")
    try:
        return {key: json.loads(text.strip().splitlines()[-1])[key] for key in keys}
    except (IndexError, KeyError, TypeError, ValueError) as error:
        raise InstallError(f"Could not read the PyTorch build information. See INSTALL.md ({error}).") from error


def parse_missing_weights(text: str) -> list[str]:
    """The weight files a check reported, one path per line; blank lines carry none."""
    return [line.strip() for line in text.splitlines() if line.strip()]


def missing_weights(model_python: Path, downloader: Path, failure: str) -> list[str]:
    """Paths of the required weight files that are missing or empty."""
    # -X utf8 keeps the printed paths readable on any platform code page.
    command = [model_python, "-I", "-B", "-X", "utf8", CHECK_WEIGHTS_SCRIPT, downloader]
    return parse_missing_weights(output(command, failure))


def weights_download(model_python: Path, downloader: Path) -> list:
    """The command that brings the weights in the folder of the downloader to the pinned revision."""
    return [model_python, "-I", "-B", "-X", "utf8", FETCH_WEIGHTS_SCRIPT, downloader, WEIGHTS_REVISION]


def download_environment(environ: dict) -> dict | None:
    """The environment of the weights download; None inherits the current one.

    The public weights are available over HTTPS, including on networks that stall Xet transfers,
    so Xet is off unless the user set the variable.
    """
    if XET in environ:
        return None
    return {**environ, XET: "1"}


def mathjax_check(node: Path, mathjax: Path) -> list:
    """The node command that loads the MathJax installed in the folder."""
    return [node, "-e", CHECK_MATHJAX, mathjax / "node_modules/mathjax-full/js/mathjax.js"]


def batch_fallback(command: list, node: Path) -> list | None:
    """The same npm call as `node npm-cli.js ...` when npm is a Windows .cmd shim, else None.

    CPython may refuse to start a batch file that is given arguments.
    """
    program = Path(os.fspath(command[0]))
    if program.suffix.lower() not in (".cmd", ".bat"):
        return None
    script = program.parent / "node_modules/npm/bin/npm-cli.js"
    return [str(node), str(script), *map(os.fspath, command[1:])] if script.is_file() else None


def result_document(build: dict, tools: dict[str, Path], mcp_python: Path, server: Path,
                    weights_revision: str | None) -> dict:
    """The JSON result: what is installed and how the MCP server is started. The weights revision is None when
    a check found weights whose revision no run has recorded yet."""
    return {
        "status": "ready",
        "model_commit": MODEL_COMMIT,
        "weights_revision": weights_revision,
        "weights_terms": WEIGHTS_URL,
        "torch_version": build["torch_version"],
        "cuda_available": build["cuda_available"],
        "cuda_build": build["cuda_build"],
        "mps_available": build["mps_available"],
        "tools": {name: str(path) for name, path in tools.items()},
        "mcp": {"command": str(mcp_python), "args": [str(server)], "working_directory": str(runtime.ROOT)},
    }


def summary(result: dict) -> str:
    """The same result for a person: the PyTorch build, the weight terms, the weights revision and the command."""
    mcp = result["mcp"]
    revision = result["weights_revision"]
    weights = (f"Scrawler-open weights: revision {revision}." if revision else
               f"Scrawler-open weights: revision not recorded. Run install.py to fetch revision {WEIGHTS_REVISION}.")
    return "\n".join([
        f"Scrawler is ready. PyTorch {result['torch_version']}, CUDA available {result['cuda_available']}, "
        f"MPS available {result['mps_available']}.",
        f"Scrawler-open weight terms: {result['weights_terms']}",
        weights,
        "Register a local stdio MCP server in your MCP client using this command:",
        f'"{mcp["command"]}" "{mcp["args"][0]}"',
    ])


def install(args: argparse.Namespace) -> dict:
    """Every installation step in order. -> the result document."""
    tools_folder, root = runtime.ROOT / "tools/scrawler", runtime.ROOT
    server, model, record = tools_folder / "mcp_server.py", root / "model", runtime.INSTALL_RECORD
    model_venv, mcp_venv = model / ".venv", tools_folder / "mcp/.venv"
    if not server.is_file():
        raise InstallError(f"MCP server is missing at '{server}'. Use a complete checkout of the Scrawler pipeline.")
    programs, gone = find_programs(record)
    for name, path in gone:
        advice = (f"Run install.py to update '{record}'." if args.check_only
                  else f"'{programs[name]}' from PATH is used and recorded instead.")
        say(f"WARNING: the recorded {name} at '{path}' is gone. {advice}")
    git, node, npm, uv = (programs[name] for name in PROGRAMS)

    if not model.exists():
        if args.check_only:
            raise InstallError(f"Scrawler-open is missing at '{model}'. Run install.py.")
        clone_model(git, model, MODEL_COMMIT)
    if not (model / ".git").exists():
        raise InstallError(f"Expected a Scrawler-open checkout at '{model}'. "
                           "Move the existing path aside before installing.")
    installed = output([git, "-C", model, "rev-parse", "--verify", "HEAD"],
                       f"Could not read the Scrawler-open version at '{model}'").strip()
    if installed != MODEL_COMMIT:
        raise InstallError(f"Scrawler-open at '{model}' is at {installed}. Expected {MODEL_COMMIT}. "
                           "Move the existing checkout aside or select the expected commit yourself.")

    model_python = local_python(model_venv, uv, args.check_only)
    mcp_python = local_python(mcp_venv, uv, args.check_only)
    if not args.check_only and not succeeded([model_python, "-I", "-B", "-c", MODEL_MODULES]):
        step([uv, "pip", "install", "--python", model_python, "--torch-backend", args.torch_backend,
              "-r", model / "requirements.txt"], "Could not install Scrawler-open Python dependencies")
    build = torch_build(model_python)
    if args.torch_backend == "cpu" and build["cuda_build"]:
        raise InstallError(f"The existing model environment uses a CUDA build of PyTorch. For a CPU-only build, "
                           f"move '{model_venv}' aside and rerun with --torch-backend cpu.")

    downloader = model / "download_weights.py"
    revision = recorded_weights_revision(record)
    missing = missing_weights(model_python, downloader, "Could not check Scrawler-open weight files")
    if args.check_only and revision not in (None, WEIGHTS_REVISION):
        raise InstallError(f"Scrawler-open weights are recorded at revision {revision}. Expected {WEIGHTS_REVISION}. "
                           "Run install.py to download them.")
    # Weights without a recorded revision are brought to the pinned one once; a file already at it is kept.
    if not args.check_only and (missing or revision != WEIGHTS_REVISION):
        say(f"Downloading noncommercial Scrawler-open weights at revision {WEIGHTS_REVISION}. Terms: {WEIGHTS_URL}")
        step(weights_download(model_python, downloader), "Could not download Scrawler-open weights",
             env=download_environment(os.environ))
        missing = missing_weights(model_python, downloader, "Could not check downloaded Scrawler-open weight files")
        revision = WEIGHTS_REVISION
    if missing:
        raise InstallError(f"Required weight files are missing or empty: {', '.join(missing)}. "
                           "Run install.py to download them.")

    mathjax = model / "tools/mathjax"
    check = mathjax_check(node, mathjax)
    if not args.check_only and not succeeded(check):
        try:
            step([npm, "--prefix", mathjax, "ci"], "Could not install MathJax")
        except NotStarted:
            alternative = batch_fallback([npm, "--prefix", mathjax, "ci"], node)
            if alternative is None:
                raise
            step(alternative, "Could not install MathJax")
    output(check, "MathJax is unavailable. Run install.py to install it")

    if not args.check_only:
        step([uv, "pip", "install", "--python", mcp_python, "--requirements", server],
             "Could not install MCP server dependencies")
        step([uv, *runtime.EXPORT, "python", "-c", CHECK_EXPORT], "Could not prepare PDF export dependencies")
    output([mcp_python, "-I", "-B", "-c", CHECK_MCP],
           "Could not load MCP server dependencies. Run install.py to install them")

    tools = {name: programs[name] for name in RECORDED}
    if not args.check_only:
        write_record(record, MODEL_COMMIT, WEIGHTS_REVISION, tools)
    return result_document(build, tools, mcp_python, server, revision)


def parse_arguments(argv: list[str] | None = None) -> argparse.Namespace:
    """The documented command line."""
    cli = argparse.ArgumentParser(prog="install.py", description=__doc__,
                                  formatter_class=argparse.RawDescriptionHelpFormatter)
    cli.add_argument("--torch-backend", choices=("auto", "cpu"), default="auto",
                     help="let uv select a PyTorch build, or install a CPU-only build; "
                          "an existing working PyTorch installation is retained")
    cli.add_argument("--check-only", action="store_true",
                     help="verify the model, Python environments, weights and MathJax without installing")
    cli.add_argument("--json", action="store_true", help="write one JSON result to stdout; progress goes to stderr")
    return cli.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    """-> 0 when Scrawler is ready, 1 for an expected error, 130 after Ctrl+C."""
    args = parse_arguments(argv)
    runtime.utf8_streams()
    try:
        result = install(args)
    except (InstallError, OSError) as error:
        return runtime.report(error, 1)
    except KeyboardInterrupt:
        return 130
    print(json.dumps(result, indent=2) if args.json else summary(result))
    return 0


if __name__ == "__main__":
    sys.exit(main())
