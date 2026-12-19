"""Exercise the installed MCP server with a sample page.

Run with the MCP interpreter. The minimal PATH option checks that
the server can find the tools recorded by the installer.

Copyright 2026 Scrawler MCP contributors.
"""

import argparse
import asyncio
import base64
import io
import json
import os
from datetime import timedelta
from pathlib import Path
from typing import Any

from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client
from mcp.types import CallToolResult, ImageContent
from PIL import Image

from scrawler_mcp import runtime

TOOLS = runtime.TOOLS
TOOLS_EXPECTED = {"validate_pages", "generate_pages", "inspect_image"}
MIN_HEIGHT = 1000
RATIO_TOLERANCE = 0.01
MAX_TIMEOUT = 3600
ERROR_LIMIT = 2000
REQUEST = {
    "title": "Пробный лист",
    "pages": [
        (
            """// @page id=01 format=A4
// @block id=B01 role=setup task=1
1

Решим уравнение $x^2=1$.
Ответ: $x=\\pm1$.
// @endblock"""
        )
    ],
}
PNG_SIGNATURE = b"\x89PNG\r\n\x1a\n"


def minimal_path() -> str:
    """Simulate a desktop client without a shell search path.

    Returns:
        Only system directories for the current platform.

    """
    if os.name != "nt":
        return os.defpath
    windows = os.environ.get("SYSTEMROOT", r"C:\Windows")
    return os.pathsep.join([str(Path(windows) / "System32"), windows])


def server_parameters(*, minimal: bool) -> StdioServerParameters:
    """Prepare the local MCP server launch settings.

    Returns:
        An interpreter, arguments and environment for stdio.

    Raises:
        RuntimeError: The MCP environment is missing.

    """
    environment = {
        name: value
        for name, value in os.environ.items()
        if name.upper() != "PATH"
    }
    environment["PATH"] = (
        minimal_path() if minimal else os.environ.get("PATH", "")
    )
    python = runtime.environment_python(TOOLS / "mcp/.venv")
    if not python.is_file():
        msg = (
            f"{python} is missing. Run the installer first, see docs/setup.md."
        )
        raise RuntimeError(msg)
    return StdioServerParameters(
        command=str(python),
        args=[str(TOOLS / "mcp_server.py")],
        env=environment,
    )


def require(condition: object, message: str) -> None:
    """Stop the smoke test when an SDK result is invalid.

    Raises:
        RuntimeError: A required response is missing or malformed.

    """
    if not condition:
        raise RuntimeError(message)


def _response(result: CallToolResult) -> dict[str, Any]:
    if result.isError or result.structuredContent is None:
        raise RuntimeError(str(result))
    return result.structuredContent


async def run(args: argparse.Namespace) -> dict[str, object]:
    """Exercise validation, layout and optional export through MCP.

    Returns:
        The observed server, report and artifact details.

    """
    limit = timedelta(seconds=args.timeout + 60)
    async with (
        stdio_client(server_parameters(minimal=args.minimal_path)) as (
            read,
            write,
        ),
        ClientSession(read, write, read_timeout_seconds=limit) as client,
    ):
        startup = await client.initialize()
        listing = await client.list_tools()
        require(
            {tool.name for tool in listing.tools} == TOOLS_EXPECTED,
            f"Tools: {sorted(tool.name for tool in listing.tools)}",
        )
        valid = await client.call_tool(
            "validate_pages", {"pages": REQUEST["pages"]}
        )
        require(
            valid.structuredContent
            == {"valid": True, "page_count": 1, "errors": []},
            str(valid),
        )
        checked = await client.call_tool(
            "generate_pages",
            dict(REQUEST, check_only=True, timeout_seconds=args.timeout),
        )
        check_data = _response(checked)
        summary = {
            "server": startup.serverInfo.name,
            "tools": sorted(TOOLS_EXPECTED),
            "validation": valid.structuredContent,
            "layout_check": check_data["status"],
        }
        if not args.check_only:
            generated = await client.call_tool(
                "generate_pages",
                dict(REQUEST, timeout_seconds=args.timeout),
            )
            data = _response(generated)
            require(data["status"] == "generated", str(data))
            image = await client.call_tool(
                "inspect_image",
                {"job_id": data["job_id"], "filename": "page1.png"},
            )
            picture = next(
                item
                for item in image.content
                if isinstance(item, ImageContent)
            )
            raw = base64.b64decode(picture.data)
            require(
                raw.startswith(PNG_SIGNATURE),
                "inspect_image did not return a PNG",
            )
            with Image.open(io.BytesIO(raw)) as rendered:
                # The server shrinks the page to its default max_side of
                # 2000 pixels; A4 keeps its proportions.
                require(
                    rendered.height >= MIN_HEIGHT
                    and abs(rendered.width / rendered.height - 2480 / 3508)
                    < RATIO_TOLERANCE,
                    f"Unexpected PNG size {rendered.size}",
                )
            summary.update(
                generated={
                    key: data[key]
                    for key in (
                        "status",
                        "job_id",
                        "pages_pdf",
                        "reference",
                        "exit_code",
                        "unchecked_symbols",
                    )
                },
                quality=data["report"]["quality"]["summary"],
                recognition_warnings=len(
                    data["report"]["recognition_warnings"]
                ),
                review_sheets=[
                    Path(path).name for path in data["review_sheets"]
                ],
            )
        return summary


def causes(error: BaseException) -> list[BaseException]:
    """Flatten grouped failures from the asynchronous client.

    Returns:
        The individual exceptions in traversal order.

    """
    if isinstance(error, BaseExceptionGroup):
        return [leaf for part in error.exceptions for leaf in causes(part)]
    return [error]


def main(argv: list[str] | None = None) -> int:
    """Exercise the installed MCP server from the command line.

    Returns:
        Zero on success or 1 after reporting the failure.

    """
    cli = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    cli.add_argument(
        "--check-only",
        action="store_true",
        help="Stop after the layout check; no page is rendered.",
    )
    cli.add_argument(
        "--minimal-path",
        action="store_true",
        help="Start the server with system folders only on PATH.",
    )
    cli.add_argument(
        "--timeout",
        type=int,
        default=1800,
        help="Seconds allowed for one generate_pages call.",
    )
    args = cli.parse_args(argv)
    if not 1 <= args.timeout <= MAX_TIMEOUT:
        cli.error("--timeout must be between 1 and 3600.")
    runtime.utf8_streams()
    try:
        outcome = asyncio.run(run(args))
    except (
        ExceptionGroup,
        RuntimeError,
        ValueError,
        OSError,
    ) as error:
        for leaf in causes(error):
            text = str(leaf).rstrip()
            if len(text) > ERROR_LIMIT:
                text = text[:ERROR_LIMIT] + " …"
            runtime.write_line(f"MCP check failed: {text}", error=True)
        return 1
    runtime.write_line(json.dumps(outcome, ensure_ascii=False, indent=2))
    runtime.write_line(
        "MCP OK" + (" (layout check only)" if args.check_only else "")
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
