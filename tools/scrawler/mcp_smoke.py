"""Connect to the installed MCP server as a client and render the sample page of the MCP guide.

    tools/scrawler/mcp/.venv/bin/python tools/scrawler/mcp_smoke.py [--check-only] [--minimal-path] [--timeout 1800]

Run it with the interpreter of tools/scrawler/mcp/.venv. It starts mcp_server.py over stdio
in a new process, lists the tools, validates the pages, checks their layout and continues the
same job with resume_job_id for the export, so the model writes the strokes once. Then it draws
one formula again and opens the PNGs through the tools. With --minimal-path the server is
started with a PATH that holds only system folders, the way a desktop client launches it.
Generation then depends on the program locations saved by install.py.
"""

import argparse
import asyncio
import base64
from datetime import timedelta
import io
import json
import os
from pathlib import Path
import sys

from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client
from mcp.types import ImageContent
from PIL import Image

import runtime

TOOLS = Path(__file__).resolve().parent
TOOLS_EXPECTED = {"validate_pages", "generate_pages", "redraw_fragments", "inspect_image"}
REQUEST = {
    "title": "Пробный лист",
    "pages": ["// @page id=01 format=A4\n// @block id=B01 role=setup task=1\n1\n\n"
              "Решим уравнение $x^2=1$.\nОтвет: $x=\\pm1$.\n// @endblock"],
}
PNG_SIGNATURE = b"\x89PNG\r\n\x1a\n"


def minimal_path() -> str:
    if os.name != "nt":
        return os.defpath
    windows = os.environ.get("SystemRoot", r"C:\Windows")
    return os.pathsep.join([os.path.join(windows, "System32"), windows])


def server_parameters(minimal: bool) -> StdioServerParameters:
    environment = {name: value for name, value in os.environ.items() if name.upper() != "PATH"}
    environment["PATH"] = minimal_path() if minimal else os.environ.get("PATH", "")
    python = runtime.environment_python(TOOLS / "mcp/.venv")
    if not python.is_file():
        raise RuntimeError(f"{python} is missing. Run the installer first, see README.md.")
    return StdioServerParameters(command=str(python), args=[str(TOOLS / "mcp_server.py")], env=environment)


def require(condition, message):
    if not condition:
        raise RuntimeError(message)


async def run(args) -> dict:
    limit = timedelta(seconds=args.timeout + 60)
    async with stdio_client(server_parameters(args.minimal_path)) as (read, write):
        async with ClientSession(read, write, read_timeout_seconds=limit) as client:
            startup = await client.initialize()
            listing = await client.list_tools()
            require({tool.name for tool in listing.tools} == TOOLS_EXPECTED,
                    f"Tools: {sorted(tool.name for tool in listing.tools)}")
            valid = await client.call_tool("validate_pages", {"pages": REQUEST["pages"]})
            require(valid.structuredContent == {"valid": True, "page_count": 1, "errors": []}, str(valid))
            checked = await client.call_tool("generate_pages", dict(REQUEST, check_only=True, timeout_seconds=args.timeout))
            require(not checked.isError, str(checked))
            summary = {"server": startup.serverInfo.name, "tools": sorted(TOOLS_EXPECTED),
                       "validation": valid.structuredContent, "layout_check": checked.structuredContent["status"]}
            if not args.check_only:
                # The strokes of the layout check are kept: the same job continues with the export.
                generated = await client.call_tool(
                    "generate_pages", dict(REQUEST, resume_job_id=checked.structuredContent["job_id"],
                                           timeout_seconds=args.timeout))
                require(not generated.isError, str(generated))
                data = generated.structuredContent
                require(data["status"] == "generated" and data["resumed"] is True
                        and data["job_id"] == checked.structuredContent["job_id"], str(data)[:2000])
                image = await client.call_tool("inspect_image", {"job_id": data["job_id"], "filename": "page1.png"})
                picture = next(item for item in image.content if isinstance(item, ImageContent))
                raw = base64.b64decode(picture.data)
                require(raw.startswith(PNG_SIGNATURE), "inspect_image did not return a PNG")
                with Image.open(io.BytesIO(raw)) as rendered:
                    # The server shrinks the page to its default max_side of 2000 pixels; A4 keeps its proportions.
                    require(rendered.height >= 1000 and abs(rendered.width / rendered.height - 2480 / 3508) < 0.01,
                            f"Unexpected PNG size {rendered.size}")
                summary.update(
                    generated={key: data[key] for key in
                               ("status", "job_id", "resumed", "pages_pdf", "reference", "exit_code", "unchecked_symbols")},
                    quality=data["report"]["quality"]["summary"],
                    recognition_warnings=len(data["report"]["recognition_warnings"]),
                    review_sheets=[Path(path).name for path in data["review_sheets"]])
                # The first formula of the page, below the task number row, is drawn again in the same job.
                piece = next(piece for row in data["report"]["pages"][0]["rows"][1:] for piece in row["pieces"]
                             if piece["kind"] == "math")
                drawn = await client.call_tool("redraw_fragments", {
                    "job_id": data["job_id"], "fragments": [{"page": 1, "text": piece["text"]}], "timeout_seconds": args.timeout})
                require(not drawn.isError, str(drawn))
                again = drawn.structuredContent
                require(again["status"] == "generated" and again["job_id"] == data["job_id"], str(again)[:2000])
                require([(found["kind"], found["text"], found["variant"]) for found in again["redrawn"]]
                        == [("math", piece["text"], piece["variant"])], str(again["redrawn"]))
                require(any(isinstance(item, ImageContent) for item in drawn.content), "redraw_fragments returned no PNG")
                # The pages keep the scale of the earlier report; the answer stays within its limits and says
                # where each drawn fragment is now.
                require(again["scale_changed"] is False and again["size_factor_before"] == again["size_factor_after"]
                        and again["density_before"] == again["density_after"], str(again)[:2000])
                require(again["pages_omitted"] == 0 and again["crops_omitted"] == 0 and again["cache_rebuilt"] is False,
                        str({key: again.get(key) for key in ("pages_omitted", "crops_omitted", "cache_rebuilt")}))
                require(all(isinstance(found.get("now"), dict) for found in again["redrawn"]), str(again["redrawn"]))
                before = Path(again["previous_output"], "page1.png").read_bytes()
                after = Path(data["output_dir"], "page1.png").read_bytes()
                require(before != after, "The page did not change after the formula was drawn again")
                require(again["report"]["pages"][0]["rows"][0]["pieces"][0]["text"] == "1", "The task number is gone")
                summary.update(redrawn={key: again[key] for key in ("redrawn", "previous_output", "also_changed_pages",
                                                                   "scale_changed", "check_seeds")},
                               redraw_quality=again["report"]["quality"]["summary"])
            return summary


def causes(error: BaseException) -> list:
    """The single failures inside an exception group, which anyio raises for a failed tool call."""
    if isinstance(error, BaseExceptionGroup):
        return [leaf for part in error.exceptions for leaf in causes(part)]
    return [error]


def main(argv=None) -> int:
    cli = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    cli.add_argument("--check-only", action="store_true", help="Stop after the layout check; no page is rendered.")
    cli.add_argument("--minimal-path", action="store_true", help="Start the server with system folders only on PATH.")
    cli.add_argument("--timeout", type=int, default=1800, help="Seconds allowed for one generate_pages call.")
    args = cli.parse_args(argv)
    if not 1 <= args.timeout <= 3600:
        cli.error("--timeout must be between 1 and 3600.")
    runtime.utf8_streams()
    try:
        outcome = asyncio.run(run(args))
    except (KeyboardInterrupt, SystemExit):
        raise
    except BaseException as error:
        for leaf in causes(error):
            text = str(leaf).rstrip()
            print(f"MCP check failed: {text[:2000]}{' …' if len(text) > 2000 else ''}", file=sys.stderr)
        return 1
    print(json.dumps(outcome, ensure_ascii=False, indent=2))
    print("MCP OK" + (" (layout check only)" if args.check_only else ""))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
