"""Locate tools and configure console output for local commands.

Copyright 2026 Scrawler MCP contributors.
"""

import json
import os
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
TOOLS = ROOT / "tools/scrawler"
# install.py writes here the absolute locations of the programs started
# at run time.
INSTALL_RECORD = ROOT / ".scrawler-install.json"
# uv command that runs layout and export with pymupdf and pillow.
EXPORT = [
    "run",
    "--quiet",
    "--no-project",
    "--python",
    "3.12",
    "--with-editable",
    f"{ROOT}[export]",
]


def utf8_streams() -> None:
    """Use UTF-8 for paths and messages on every console."""
    for stream in (sys.stdout, sys.stderr):
        if callable(reconfigure := getattr(stream, "reconfigure", None)):
            reconfigure(encoding="utf-8", errors="backslashreplace")


def write_line(message: str, *, error: bool = False) -> None:
    """Flush one progress line to stderr or one result to stdout."""
    stream = sys.stderr if error else sys.stdout
    stream.write(message + "\n")
    stream.flush()


def report(error: BaseException, code: int = 1) -> int:
    """Write one diagnostic line to stderr.

    Returns:
        The requested exit status.

    """
    write_line(f"ERROR: {error}", error=True)
    return code


def environment_python(environment: Path) -> Path:
    """Locate the interpreter for this platform.

    Returns:
        The Python path inside the environment.

    """
    return environment / (
        "Scripts/python.exe" if os.name == "nt" else "bin/python"
    )


def installed_tools(record: Path | None = None) -> dict[str, Path]:
    """Read executable paths saved during installation.

    Returns:
        Recorded paths or an empty mapping for a missing record.

    """
    try:
        document = json.loads(
            (INSTALL_RECORD if record is None else record).read_text(
                encoding="utf-8"
            )
        )
    except (OSError, ValueError):
        return {}
    tools = document.get("tools") if isinstance(document, dict) else None
    if not isinstance(tools, dict):
        return {}
    return {
        name: Path(path)
        for name, path in tools.items()
        if isinstance(name, str) and isinstance(path, str)
    }


def usable(path: Path) -> bool:
    """Check that a recorded executable is still available.

    Returns:
        Whether the file can be started on this platform.

    """
    return path.is_file() and (os.name == "nt" or os.access(path, os.X_OK))


def tool_path(name: str, record: Path | None = None) -> str | None:
    """Look up a program in the installation record and PATH.

    Returns:
        The chosen executable or None.

    """
    recorded = installed_tools(record).get(name)
    if recorded is not None and usable(recorded):
        return str(recorded)
    return shutil.which(name)


def search_path(record: Path | None = None) -> str:
    """Put directories of recorded tools first in PATH.

    Returns:
        The search path for child processes.

    """
    folders = []
    for path in installed_tools(record).values():
        if usable(path) and str(path.parent) not in folders:
            folders.append(str(path.parent))
    return os.pathsep.join([*folders, os.environ.get("PATH", "")])
