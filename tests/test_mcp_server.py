"""Unit and official SDK STDIO tests for the local MCP server.

Copyright 2026 Scrawler MCP contributors.
"""

import asyncio
import base64
import csv
import io
import json
import os
import sys
import unittest
from datetime import timedelta
from importlib.util import find_spec
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import override
from unittest.mock import patch

from scrawler_mcp import process
from tests.checks import equal, present, raises, require

sdk = find_spec("mcp")
if sdk is None or sdk.origin is None or find_spec("PIL") is None:
    msg = "Install the MCP script dependencies to run these tests."
    raise unittest.SkipTest(msg)

else:
    from mcp import ClientSession, StdioServerParameters
    from mcp.client.stdio import stdio_client
    from mcp.types import ImageContent
    from PIL import Image

    from scrawler_mcp import mcp_server, runtime

PAGE = """// @page id=01 format=A4
// @block id=B01 role=setup task=12
12
Условие $x^2=1$.
// @endblock
"""


def report(page_count: int) -> dict[str, object]:
    """Create a minimal layout report.

    Returns:
        One empty entry per requested page.

    """
    return {
        "seed": 42,
        "pages": [{} for _ in range(page_count)],
        "recognition_warnings": [],
        "quality": {"summary": {}, "flagged": []},
    }


async def running(pid: int) -> bool:
    """Poll briefly for process termination.

    Returns:
        Whether the process still exists.

    Raises:
        RuntimeError: Windows tasklist failed.

    """
    if sys.platform == "win32":
        tasklist = Path(os.environ["SYSTEMROOT"]) / "System32/tasklist.exe"
        for _ in range(20):
            output = await process.execute(
                [
                    str(tasklist),
                    "/FI",
                    f"PID eq {pid}",
                    "/FO",
                    "CSV",
                    "/NH",
                ],
                stdout=asyncio.subprocess.PIPE,
            )
            if output.returncode:
                raise RuntimeError(output.stderr)
            entries = csv.reader(output.stdout.splitlines())
            if not any(row[1:2] == [str(pid)] for row in entries):
                return False
            await asyncio.sleep(0.5)
        return True
    for _ in range(20):
        try:
            os.kill(pid, 0)
        except ProcessLookupError:
            return False
        except PermissionError:
            return True
        await asyncio.sleep(0.5)
    return True


class LocalToolsTest(unittest.TestCase):
    """Validate sources, paths and job metadata."""

    @override
    def setUp(self) -> None:
        temporary = TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name).resolve()
        patched = patch.object(mcp_server, "ROOT", self.root)
        patched.start()
        self.addCleanup(patched.stop)

    def test_generator_needs_the_model_environment_and_uv(self) -> None:
        """Check the model and uv before starting a job."""
        with patch.object(mcp_server, "tool_path", lambda _name: None):
            with raises(RuntimeError, "Missing model/.venv, uv"):
                mcp_server.generator_path()
            python = runtime.environment_python(self.root / "model/.venv")
            python.parent.mkdir(parents=True)
            python.touch()
            with raises(RuntimeError, "Missing uv"):
                mcp_server.generator_path()
        command = mcp_server.generator_path()
        equal(command[:3], [sys.executable, "-X", "utf8"])
        require(command[3].endswith("generate.py"))

    @staticmethod
    def test_source_validation_requires_exactly_one_explicit_page() -> None:
        """Require one explicit page per submitted source."""
        equal(mcp_server.validate_sources([PAGE]), [])
        no_header = PAGE.split("\n", 1)[1]
        invalid_figure = PAGE + "// @figure id=F1 anchor=other"
        second_page = PAGE.replace("id=01", "id=02")
        incomplete_math = PAGE.replace("x^2=1$", "x^2=1")
        errors = mcp_server.validate_sources([
            no_header,
            invalid_figure,
            PAGE + second_page,
            incomplete_math,
        ])
        equal(len(errors), 4)
        require("page_01.txt:1:" in errors[0])
        require("anchor" in errors[1])
        require("one @page" in errors[2])
        require("Unclosed LaTeX" in errors[3])

    def test_reference_default_fallback_and_custom_path_boundary(self) -> None:
        """Confine custom samples to the reference directory."""
        examples = self.root / "model/examples"
        examples.mkdir(parents=True)
        (examples / "ref_hwr200.npy").touch()
        (examples / "ref_hwr200.json").write_text(
            '{"text": "Пример"}', encoding="utf-8"
        )
        equal(mcp_server.reference_files(None)[0], "public_hwr200")

        refs = self.root / "references"
        refs.mkdir()
        (refs / "my_line.npy").touch()
        equal(mcp_server.reference_files(None)[0], "public_hwr200")
        (refs / "my_line.txt").write_text("Мой образец", encoding="utf-8")
        equal(mcp_server.reference_files(None)[0], "personal")
        equal(mcp_server.reference_files("my_line")[0], "custom")
        with raises(ValueError):
            mcp_server.reference_files("../my_line")

    def test_job_creation_is_unique_and_an_incomplete_export_cannot_pass(
        self,
    ) -> None:
        """Reject incomplete exports even when a report exists."""
        job = mcp_server.create_job("Проба / текст")
        other = mcp_server.create_job("Проба / текст")
        require(job != other)
        equal(job.parent, self.root / "generations")
        work = job / "work"
        work.mkdir()
        (work / "layout-report.json").write_text(
            json.dumps(report(1)), encoding="utf-8"
        )
        with raises(ValueError, "complete set"):
            mcp_server.finish(job, {}, 1, check_only=False)
        for job_id, filename in (
            ("../../other", "page1.png"),
            (job.name, "../reference/sample.png"),
        ):
            with raises(ValueError):
                mcp_server.artifact_png(job_id, filename)


# Launch the actual server in a separate process with a temporary
# checkout and substitute only the generator. The transport and tool
# registration are real.
STDIO_FIXTURE = r"""
import json
from pathlib import Path
import sys

sys.path.insert(0, sys.argv[1])
from PIL import Image
from scrawler_mcp import mcp_server as server

server.ROOT = Path(sys.argv[2]).resolve()
server.generator_path = lambda: [
    sys.executable,
    "-X",
    "utf8",
    "generate.py",
]


async def generator(command, log, timeout):
    work = log.parent
    job = work.parent
    sources = sorted(work.glob("page_*.txt"))
    assert (
        sources[0].read_text(encoding="utf-8").startswith("// @page")
    )
    assert (work / "reference/sample.txt").read_text(
        encoding="utf-8"
    ) == "Пробная строка"
    assert command[:5] == [
        sys.executable,
        "-X",
        "utf8",
        "generate.py",
        "--input",
    ]
    assert [
        Path(path) for path in command[5 : command.index("--seed")]
    ] == sources
    options = dict(
        zip(
            command[command.index("--seed") :: 2],
            command[command.index("--seed") + 1 :: 2],
        )
    )
    margin = float(options.pop("--margin-mm"))
    assert margin == 6 and 5 <= margin <= 15, options
    assert options == {
        "--seed": "42",
        "--check-seeds": "0",
        "--reference": str(work / "reference/sample.npy"),
        "--reference-text": str(work / "reference/sample.txt"),
    }, options
    log.write_text(
        "Symbols the classifier does not check: \u03b1 β\n1 A4 pages.\n",
        encoding="utf-8",
    )
    if timeout == 1:
        raise TimeoutError
    if "--check-only" in command:
        report_name = "layout-check.json"
    else:
        report_name = "layout-report.json"
        output = job / "output"
        output.mkdir()
        (output / "pages.pdf").write_bytes(b"%PDF")
        for i in range(1, len(sources) + 1):
            (output / f"page{i}.pdf").write_bytes(b"%PDF")
            (output / f"page{i}.svg").write_text(
                "<svg/>", encoding="utf-8"
            )
            Image.new("RGB", (2480, 3508), "white").save(
                output / f"page{i}.png"
            )
        Image.new("RGB", (800, 2200), "white").save(
            work / "review-sheet.png"
        )
    report = {
        "pages": [{} for _ in sources],
        "quality": {"summary": {"weak": 1}},
        "recognition_warnings": [],
        "size_factor": 0.97,
    }
    (work / report_name).write_text(
        json.dumps(report), encoding="utf-8"
    )
    return 0


server.run_generator = generator
server.server.run(transport="stdio")
"""


class StdioTest(unittest.IsolatedAsyncioTestCase):
    """Exercise cancellation and the MCP client protocol."""

    @staticmethod
    async def test_generator_timeout_terminates_process_tree() -> None:
        """Stop child processes when generation times out."""
        child_code = (
            "import subprocess, sys, time; "
            "child = subprocess.Popen([sys.executable, '-c', 'import time; "
            "time.sleep(30)']); "
            "print(child.pid, flush=True); time.sleep(30)"
        )
        with TemporaryDirectory() as temporary:
            log = Path(temporary) / "generation.log"
            with raises(TimeoutError):
                await mcp_server.run_generator(
                    [sys.executable, "-c", child_code], log, 2
                )
            child_pid = int(log.read_text(encoding="utf-8").strip())
            require(not await running(child_pid))

    @staticmethod
    async def test_generator_children_get_utf8_and_the_recorded_path() -> None:
        """Propagate UTF-8 mode and recorded tools to the child."""
        with TemporaryDirectory() as temporary:
            folder = await asyncio.to_thread(Path(temporary).resolve)
            program = (
                folder / "tools" / ("node.exe" if os.name == "nt" else "node")
            )
            program.parent.mkdir()
            program.touch()
            program.chmod(0o755)
            (folder / "record.json").write_text(
                json.dumps({"tools": {"node": str(program)}}), encoding="utf-8"
            )
            log = folder / "generation.log"
            code = (
                "import os; print(os.environ['PYTHONUTF8']); "
                "print(os.environ['PATH'].split(os.pathsep)[0])"
            )
            with patch.object(
                runtime, "INSTALL_RECORD", folder / "record.json"
            ):
                equal(
                    await mcp_server.run_generator(
                        [sys.executable, "-c", code], log, 60
                    ),
                    0,
                )
            utf8, first = log.read_text(encoding="utf-8").splitlines()
            equal((utf8, first), ("1", str(program.parent)))

    @staticmethod
    async def test_stdio_handshake_validation_generation_and_image() -> None:
        """Exercise the stdio protocol with a simulated generator.

        Raises:
            TypeError: The image tool returned a different content type.

        """
        with TemporaryDirectory() as temporary:
            model = Path(temporary) / "model/examples"
            model.mkdir(parents=True)
            (model / "ref_hwr200.npy").touch()
            (model / "ref_hwr200.json").write_text(
                '{"text": "Пробная строка"}', encoding="utf-8"
            )
            params = StdioServerParameters(
                command=sys.executable,
                args=[
                    "-c",
                    STDIO_FIXTURE,
                    str(runtime.ROOT / "src"),
                    temporary,
                ],
            )
            async with (
                stdio_client(params) as (read, write),
                ClientSession(
                    read, write, read_timeout_seconds=timedelta(seconds=30)
                ) as client,
            ):
                startup = await client.initialize()
                require(
                    "preserve its content, order and notation"
                    in present(startup.instructions)
                )
                listing = await client.list_tools()
                equal(
                    {item.name for item in listing.tools},
                    {"validate_pages", "generate_pages", "inspect_image"},
                )
                valid = await client.call_tool(
                    "validate_pages", {"pages": [PAGE]}
                )
                equal(
                    valid.structuredContent,
                    {"valid": True, "page_count": 1, "errors": []},
                )

                rejected = await client.call_tool(
                    "generate_pages", {"pages": ["Plain text"]}
                )
                require(rejected.isError)
                equal(
                    present(rejected.structuredContent)["code"],
                    "invalid_source",
                )
                checked = await client.call_tool(
                    "generate_pages", {"pages": [PAGE], "check_only": True}
                )
                require(not checked.isError, checked)
                check_data = present(checked.structuredContent)
                equal(check_data["status"], "checked")
                require(
                    check_data["report_path"].endswith("layout-check.json")
                )

                generated = await client.call_tool(
                    "generate_pages", {"pages": [PAGE], "title": "Проба"}
                )
                require(not generated.isError, generated)
                data = present(generated.structuredContent)
                equal(data["status"], "generated")
                equal(data["visual_review"], "pending")
                equal(data["reference"]["kind"], "public_hwr200")
                equal(data["report"]["quality"]["summary"], {"weak": 1})
                equal(data["unchecked_symbols"], ["\u03b1", "β"])
                require(data["review_sheets"][0].endswith("review-sheet.png"))
                require(data["job_id"] != check_data["job_id"])
                require(
                    await asyncio.to_thread(Path(data["pages_pdf"]).is_file)
                )

                image = await client.call_tool(
                    "inspect_image",
                    {
                        "job_id": data["job_id"],
                        "filename": "page1.png",
                        "box": [0, 0, 400, 200],
                    },
                )
                require(not image.isError, image)
                content = image.content[1]
                if not isinstance(content, ImageContent):
                    raise TypeError(type(content))
                equal(content.mimeType, "image/png")
                with Image.open(
                    io.BytesIO(base64.b64decode(content.data))
                ) as rendered:
                    equal(rendered.size, (400, 200))

                timeout = await client.call_tool(
                    "generate_pages",
                    {"pages": [PAGE], "timeout_seconds": 1},
                )
                require(timeout.isError)
                equal(present(timeout.structuredContent)["code"], "timeout")
                require(
                    await asyncio.to_thread(
                        Path(
                            present(timeout.structuredContent)["log_path"]
                        ).is_file
                    )
                )


if __name__ == "__main__":
    unittest.main()
