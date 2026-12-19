"""Paths, installed programs and console output shared by the installer and the generation entry points."""

import json
import os
from pathlib import Path
import shutil
import sys

ROOT = Path(__file__).resolve().parents[2]
# install.py writes here the Scrawler-open commit, the weights revision and the absolute locations of the
# programs started at run time.
INSTALL_RECORD = ROOT / ".scrawler-install.json"
# uv command that runs layout and export. pymupdf and pillow are pinned to the versions the export was checked
# with: a later release may change the pages.
EXPORT = ["run", "--quiet", "--no-project", "--python", "3.12", "--with", "pymupdf==2.3", "--with", "pillow==13.0.0"]


def utf8_streams() -> None:
    """Paths and messages with non-ASCII text survive any console code page."""
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8", errors="backslashreplace")


def report(error: BaseException, code: int = 1) -> int:
    """One line on stderr starting with ERROR:, without a traceback. -> the exit code."""
    print(f"ERROR: {error}", file=sys.stderr)
    return code


def environment_python(environment: Path) -> Path:
    """The interpreter of a virtual environment on this operating system."""
    return environment / ("Scripts/python.exe" if os.name == "nt" else "bin/python")


def read_record(record: Path | None = None) -> dict:
    """The document install.py wrote: model commit, weights revision and tools. Empty without a readable one."""
    try:
        document = json.loads((INSTALL_RECORD if record is None else record).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    return document if isinstance(document, dict) else {}


def installed_tools(record: Path | None = None) -> dict:
    """Programs located by install.py as {name: absolute path}. Empty without a record.

    A desktop MCP client may start the server without the shell PATH, so the
    recorded locations are used before PATH.
    """
    tools = read_record(record).get("tools")
    if not isinstance(tools, dict):
        return {}
    return {name: Path(path) for name, path in tools.items()
            if isinstance(name, str) and isinstance(path, str)}


def usable(path: Path) -> bool:
    """Whether a recorded program can still be started."""
    return path.is_file() and (os.name == "nt" or os.access(path, os.X_OK))


def tool_path(name: str, record: Path | None = None) -> str | None:
    """Where a program is started: its recorded location when that still works, else PATH."""
    recorded = installed_tools(record).get(name)
    if recorded is not None and usable(recorded):
        return str(recorded)
    return shutil.which(name)


def search_path(record: Path | None = None) -> str:
    """PATH for child processes, with the folders of the recorded programs first.

    The model starts node by name; this keeps it reachable for a server that was
    launched without the shell PATH.
    """
    folders = []
    for path in installed_tools(record).values():
        if usable(path) and str(path.parent) not in folders:
            folders.append(str(path.parent))
    return os.pathsep.join([*folders, os.environ.get("PATH", "")])
