"""Run local programs with an explicit argument vector.

Copyright 2026 Scrawler MCP contributors.
"""

import asyncio
from collections.abc import Mapping, Sequence
from contextlib import suppress
from dataclasses import dataclass
from pathlib import Path
from typing import IO, TypedDict, Unpack

type Command = Sequence[str | Path]


class RunOptions(TypedDict, total=False):
    """Routing and limits for child processes."""

    cwd: Path
    env: Mapping[str, str] | None
    stdout: int | IO[str]
    stderr: int | IO[str]
    timeout: float


@dataclass(frozen=True)
class CompletedProcess:
    """Exit status and any captured UTF-8 output."""

    args: Command
    returncode: int
    stdout: str = ""
    stderr: str = ""


async def execute(
    command: Command, **options: Unpack[RunOptions]
) -> CompletedProcess:
    """Run one child, reaping it even on timeout or cancellation.

    Returns:
        The exit code and any captured output.

    """
    child = await asyncio.create_subprocess_exec(
        *map(str, command),
        cwd=options.get("cwd"),
        env=options.get("env"),
        stdout=options.get("stdout"),
        stderr=options.get("stderr"),
    )
    try:
        async with asyncio.timeout(options.get("timeout")):
            out, err = await child.communicate()
    finally:
        if child.returncode is None:
            with suppress(ProcessLookupError):
                child.kill()
        code = await child.wait()
    return CompletedProcess(
        command,
        code,
        (out or b"").decode(errors="replace"),
        (err or b"").decode(errors="replace"),
    )


def run(command: Command, **options: Unpack[RunOptions]) -> CompletedProcess:
    """Run a local command from a synchronous entry point.

    Returns:
        The completed command and decoded streams.

    """
    return asyncio.run(execute(command, **options))
