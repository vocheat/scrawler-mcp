"""Test command construction and worker lifetime with local fixtures.

Copyright 2026 Scrawler MCP contributors.
"""

import asyncio
import contextlib
import io
import json
import os
import signal
import sys
import threading
import time
import unittest
from collections.abc import Callable, Sequence
from importlib import import_module
from importlib.util import find_spec
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import override
from unittest.mock import patch

from scrawler_mcp import generate, process, runtime
from scrawler_mcp.render import ink_worker
from tests.checks import equal, raises, require

RUN = process.run
PAGE = (
    "// @page id=01 format=A4\n// @block id=B01 role=setup task=1\n1\n// "
    "@endblock\n"
)

# A worker that reports the code os._exit gives it, and its short-lived
# launcher.
ORPHAN_WORKER = r"""
import os, sys, time
sys.path.insert(0, sys.argv[1])
from scrawler_mcp.render import ink_worker
exit_now = os._exit
def report(code):
    with open(sys.argv[2], "w") as target:
        target.write(str(code))
    exit_now(code)
os._exit = report
ink_worker.stop_with_launcher(os.getppid())
print("ready", flush=True)
time.sleep(60)
"""
ORPHAN_LAUNCHER = r"""
import subprocess, sys

worker = subprocess.Popen(
    [sys.executable, "-X", "utf8", "-B", "-c", *sys.argv[1:4]],
    stdin=subprocess.DEVNULL,
    stdout=subprocess.PIPE,
    stderr=subprocess.DEVNULL,
)
ready = worker.stdout.readline().strip() == b"ready"
if not ready:
    worker.kill()
print(worker.pid if ready else 0, flush=True)
"""


class _GenerationCase(unittest.TestCase):
    @override
    def setUp(self) -> None:
        temporary = TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name).resolve()
        self.replace(generate, "ROOT", self.root)
        settings = patch.dict(os.environ)
        settings.start()
        self.addCleanup(settings.stop)
        for name in ("SCRAWLER_DEVICE", "SCRAWLER_DISABLE_MKLDNN"):
            os.environ.pop(name, None)
        self.job = self.root / "generations" / "задача"  # non-ASCII on purpose
        self.work = self.job / "work"
        self.first, self.second = (
            self.page(self.work, "page_01.txt"),
            self.page(self.work, "page_02.txt"),
        )
        self.python = runtime.environment_python(self.root / "model/.venv")
        self.python.parent.mkdir(parents=True)
        self.python.touch()
        self.uv, self.node = self.tool("bin", "uv"), self.tool("node", "node")
        self.record = self.root / ".scrawler-install.json"
        self.record.write_text(
            json.dumps({
                "tools": {"uv": str(self.uv), "node": str(self.node)}
            }),
            encoding="utf-8",
        )
        self.sample, self.transcription = (
            self.root / "sample.npy",
            self.root / "sample.txt",
        )
        self.pair = [
            "--reference",
            str(self.sample),
            "--reference-text",
            str(self.transcription),
        ]
        for path in (self.sample, self.transcription):
            path.write_bytes(b"sample")

    def replace(self, owner: object, name: str, value: object) -> None:
        patched = patch.object(owner, name, value)
        patched.start()
        self.addCleanup(patched.stop)

    @staticmethod
    def page(work: Path, name: str) -> Path:
        work.mkdir(parents=True, exist_ok=True)
        path = work / name
        path.write_text(PAGE, encoding="utf-8")
        return path

    def tool(self, folder: str, name: str) -> Path:
        """Create an executable in the simulated installation.

        Returns:
            The path recorded by the installer.

        """
        path = (
            self.root / folder / (name + (".exe" if os.name == "nt" else ""))
        )
        path.parent.mkdir(exist_ok=True)
        path.touch()
        if os.name != "nt":
            path.chmod(0o755)
        return path

    def enter(self, folder: Path) -> None:
        """Make folder the current directory until the test ends."""
        previous = Path.cwd()
        os.chdir(folder)
        self.addCleanup(
            os.chdir, previous
        )  # runs before the temporary folder is removed

    @staticmethod
    def quiet() -> tuple[contextlib.ExitStack, io.StringIO, io.StringIO]:
        """Capture output without reconfiguring the test console.

        Returns:
            The cleanup stack and captured streams.

        """
        stdout, stderr = io.StringIO(), io.StringIO()
        stack = contextlib.ExitStack()
        stack.enter_context(contextlib.redirect_stdout(stdout))
        stack.enter_context(contextlib.redirect_stderr(stderr))
        return stack, stdout, stderr

    def generate(
        self,
        *arguments: str,
        codes: Sequence[int] = (0, 0),
        observe: Callable[[list[str]], None] | None = None,
    ) -> tuple[
        int, str, list[tuple[list[str], dict[str, str], dict[str, object]]]
    ]:
        """Run the CLI with recording stand-ins for both stages.

        Returns:
            Exit code, stderr and the ordered command log.

        """
        calls: list[tuple[list[str], dict[str, str], dict[str, object]]] = []
        statuses = iter(codes)

        def run(
            command: list[str], *, env: dict[str, str], **options: object
        ) -> process.CompletedProcess:
            if observe is not None:
                observe(command)
            calls.append((command, env, options))
            return process.CompletedProcess(command, next(statuses, 0))

        stack, _, stderr = self.quiet()
        with stack, patch.object(process, "run", run):
            code = generate.main([*arguments])
        return code, stderr.getvalue(), calls


class InputTests(_GenerationCase):
    """Validate job directories and source ordering."""

    def test_one_work_folder_and_the_default_options(self) -> None:
        """Check default arguments for a single work folder."""
        before = dict(os.environ)
        code, stderr, calls = self.generate(
            "--input", str(self.work), *self.pair
        )
        equal((code, stderr), (0, ""))
        ink, export = calls[0][0], calls[1][0]
        equal(ink[ink.index("--launcher-pid") + 2 : -4], [str(self.work)])
        equal(
            export[export.index("scrawler_mcp.render.export") + 1 :],
            [
                str(self.work),
                "--seed",
                "42",
                "--margin-mm",
                "6",
                "--check-seeds",
                "0",
            ],
        )
        equal(
            dict(os.environ), before
        )  # only the children get the changed environment

    def test_a_folder_with_another_name_is_rejected(self) -> None:
        """Reject a directory outside the job layout."""
        draft = self.page(self.job / "draft", "page_01.txt").parent
        code, stderr, calls = self.generate("--input", str(draft), *self.pair)
        equal((code, calls), (1, []))
        equal(
            stderr,
            (
                "ERROR: Place the input TXT files in the work folder of a "
                "generation job.\n"
            ),
        )

    def test_folder_case_follows_the_file_system(self) -> None:
        """Respect platform rules for path case."""
        work = self.page(
            self.root / "generations" / "other" / "Work", "page_01.txt"
        ).parent
        code, _, calls = self.generate("--input", str(work), *self.pair)
        equal(
            code, 0 if os.name == "nt" else 1
        )  # Windows treats Work and work as one folder name
        equal(len(calls), 2 if os.name == "nt" else 0)

    def test_explicit_files_of_one_work_folder_keep_their_order(self) -> None:
        """Preserve the order of explicitly listed TXT files."""
        code, _, calls = self.generate(
            "--input", str(self.second), str(self.first), *self.pair
        )
        equal(code, 0)
        ink, export = calls[0][0], calls[1][0]
        expected = [str(self.second), str(self.first)]
        equal(
            ink[ink.index("--launcher-pid") + 2 : ink.index("--ref")], expected
        )
        equal(
            export[
                export.index("scrawler_mcp.render.export") + 1 : export.index(
                    "--seed"
                )
            ],
            expected,
        )

    def test_files_from_different_work_folders_are_rejected(self) -> None:
        """Reject a request spanning two jobs."""
        other = self.page(
            self.root / "generations" / "other" / "work", "page_01.txt"
        )
        code, stderr, calls = self.generate(
            "--input", str(self.first), str(other), *self.pair
        )
        equal((code, calls), (1, []))
        equal(
            stderr,
            (
                "ERROR: All source files of one task must be in the same "
                "work folder.\n"
            ),
        )

    def test_a_folder_among_files_is_rejected(self) -> None:
        """Reject directories mixed with explicit files."""
        for items in ([self.first, self.work], [self.work, self.first]):
            code, stderr, calls = self.generate(
                "--input", *map(str, items), *self.pair
            )
            equal((code, calls), (1, []))
            equal(
                stderr,
                (
                    "ERROR: Pass either one work directory or explicit "
                    "source files.\n"
                ),
            )

    def test_a_file_outside_a_work_folder_is_rejected(self) -> None:
        """Reject an input outside work."""
        outside = self.page(self.job, "page_01.txt")
        code, stderr, calls = self.generate(
            "--input", str(outside), *self.pair
        )
        equal((code, calls), (1, []))
        equal(
            stderr,
            "ERROR: Place the input in the work folder of a generation job.\n",
        )

    def test_a_missing_input_is_rejected(self) -> None:
        """Report the path of a missing input."""
        missing = self.work / "page_03.txt"
        code, stderr, calls = self.generate(
            "--input", str(missing), *self.pair
        )
        equal((code, calls), (1, []))
        equal(stderr, f"ERROR: Source not found: {missing}\n")

    def test_an_existing_output_is_kept_unless_nothing_is_exported(
        self,
    ) -> None:
        """Protect an existing export during rendering and checks."""
        output = self.job / "output"
        output.mkdir()
        (output / "pages.pdf").write_bytes(b"kept")
        code, stderr, calls = self.generate(
            "--input", str(self.work), *self.pair
        )
        equal((code, calls), (1, []))
        equal(
            stderr,
            f"ERROR: {output} already exists. Move it into work to preserve "
            "it "
            "before exporting again.\n",
        )
        code, _, calls = self.generate(
            "--input", str(self.work), "--check-only", *self.pair
        )
        equal(
            (code, calls[1][0][-1]), (0, "--check-only")
        )  # the last argument of export.py
        equal((output / "pages.pdf").read_bytes(), b"kept")

    def test_margin_must_be_between_5_and_15(self) -> None:
        """Accept only margins from 5 to 15 millimetres."""
        for margin in ("4.9", "15.1", "nan"):
            code, stderr, calls = self.generate(
                "--input", str(self.work), "--margin-mm", margin, *self.pair
            )
            equal((code, calls), (1, []))
            equal(stderr, "ERROR: --margin-mm must be between 5 and 15.\n")
        for margin, argument in (
            ("5", "5"),
            ("6", "6"),
            ("6.25", "6.25"),
            ("7.5", "7.5"),
            ("15", "15"),
        ):
            code, _, calls = self.generate(
                "--input", str(self.work), "--margin-mm", margin, *self.pair
            )
            equal(code, 0)
            equal(
                calls[1][0][-3], argument
            )  # invariant, without a trailing .0


class StageTests(_GenerationCase):
    """Exercise child command construction and exit handling."""

    def test_stage_commands_and_the_child_environment(self) -> None:
        """Pass the recorded tools and UTF-8 mode to each stage."""
        with patch.dict(os.environ, {"SCRAWLER_TEST": "kept"}):
            code, _, calls = self.generate(
                "--input",
                str(self.second),
                str(self.first),
                *self.pair,
                "--seed",
                "7",
                "--margin-mm",
                "7.5",
                "--check-seeds",
                "3",
            )
        equal(code, 0)
        ink, export = calls[0][0], calls[1][0]
        equal(
            ink,
            [
                str(self.python),
                "-m",
                "scrawler_mcp.render.ink_worker",
                "--launcher-pid",
                str(os.getpid()),
                str(self.second),
                str(self.first),
                "--ref",
                str(self.sample),
                "--ref-text",
                str(self.transcription),
            ],
        )
        equal(
            export,
            [
                str(self.uv),
                *runtime.EXPORT,
                "python",
                "-m",
                "scrawler_mcp.render.export",
                str(self.second),
                str(self.first),
                "--seed",
                "7",
                "--margin-mm",
                "7.5",
                "--check-seeds",
                "3",
            ],
        )
        require(calls[0][1] is calls[1][1])
        folders = (
            os.pathsep.join([str(self.uv.parent), str(self.node.parent)])
            + os.pathsep
        )
        for _command, environment, options in calls:
            equal(
                options, {}
            )  # the children write to the streams of this process
            equal(environment["PYTHONUTF8"], "1")
            equal(environment["SCRAWLER_TEST"], "kept")
            require(environment is not os.environ)
            equal(environment["PATH"], runtime.search_path(self.record))
            require(
                environment["PATH"].startswith(folders), environment["PATH"]
            )

    def test_a_failing_stage_sets_the_exit_code_and_stops_the_next_stage(
        self,
    ) -> None:
        """Stop after failure and forward the child status."""
        failing = [sys.executable, "-c", "import sys; sys.exit(3)"]
        for number, message in enumerate((
            "Handwriting generation failed (3).",
            "Layout or export failed (3).",
        )):
            commands = []

            def run(
                command: list[str],
                *,
                env: dict[str, str],
                calls: list[list[str]] = commands,
                stage: int = number,
            ) -> process.CompletedProcess:
                calls.append(command)
                return (
                    RUN(failing, env=env)
                    if len(calls) == stage + 1
                    else process.CompletedProcess(command, 0)
                )

            stderr = io.StringIO()
            with (
                patch.object(process, "run", run),
                contextlib.redirect_stderr(stderr),
            ):
                code = generate.main(["--input", str(self.work), *self.pair])
            equal((code, len(commands)), (3, number + 1))
            equal(stderr.getvalue(), f"ERROR: {message}\n")

    def test_retry_signalled_handwriting_once_on_cpu(
        self,
    ) -> None:
        """Retry on CPU once after a signal on macOS."""

        def attempts(
            codes: list[int],
        ) -> tuple[int, str, list[tuple[list[str], dict[str, str]]]]:
            """Replay a sequence of child exit codes.

            Returns:
                The exit code, diagnostics and attempted commands.

            """
            calls: list[tuple[list[str], dict[str, str]]] = []
            statuses = iter(codes)

            def run(
                command: list[str], *, env: dict[str, str]
            ) -> process.CompletedProcess:
                calls.append((
                    command,
                    dict(env),
                ))  # a copy: the retry changes the environment object
                return process.CompletedProcess(command, next(statuses, 0))

            stack, _, stderr = self.quiet()
            with stack, patch.object(process, "run", run):
                code = generate.main(["--input", str(self.work), *self.pair])
            return code, stderr.getvalue(), calls

        with patch.object(
            sys, "platform", "darwin"
        ):  # Apple Silicon, where the Metal accelerator aborts
            code, stderr, calls = attempts([-6, 0, 0])
            equal(
                (code, len(calls)), (0, 3)
            )  # the first attempt, the attempt on the CPU, the export
            require("SCRAWLER_DEVICE" not in calls[0][1])
            equal(
                [call[1]["SCRAWLER_DEVICE"] for call in calls[1:]],
                ["cpu", "cpu"],
            )
            equal(calls[0][0], calls[1][0])
            require(
                (
                    "The handwriting process was stopped by a signal. One "
                    "more attempt on the CPU: "
                    "SCRAWLER_DEVICE=cpu"
                )
                in stderr
            )

            with patch.dict(
                os.environ, {"SCRAWLER_DEVICE": "mps"}
            ):  # the device chosen by the user is respected
                code, stderr, calls = attempts([-6])
            equal((code, len(calls)), (1, 1))
            equal(stderr, "ERROR: Handwriting generation failed (-6).\n")

            with patch.dict(
                os.environ, {"SCRAWLER_DEVICE": ""}
            ):  # an empty variable leaves the choice automatic
                code, _, calls = attempts([-6, 0, 0])
            equal((code, len(calls)), (0, 3))

            code, stderr, calls = attempts([0, -6])
            equal(
                (code, len(calls)), (1, 2)
            )  # the export is not started again
            equal(stderr, "ERROR: Layout or export failed (-6).\n")

        with patch.object(
            sys, "platform", "linux"
        ):  # elsewhere a signal is an ordinary failure
            code, stderr, calls = attempts([-6])
            equal((code, len(calls)), (1, 1))
            equal(stderr, "ERROR: Handwriting generation failed (-6).\n")

    def test_interrupt_and_a_malformed_command_line(self) -> None:
        """Distinguish interruption from argument parsing errors."""

        def interrupted(_command: list[str], **_options: object) -> None:
            raise KeyboardInterrupt

        stack, _, stderr = self.quiet()
        with stack, patch.object(process, "run", interrupted):
            equal(generate.main(["--input", str(self.work), *self.pair]), 130)
            equal(stderr.getvalue(), "")  # no traceback
            with raises(
                SystemExit
            ) as stopped:  # argparse: --input is required
                generate.main(["--margin-mm", "6"])
        equal(stopped.exception.code, 2)
        require(
            "the following arguments are required: --input"
            in stderr.getvalue()
        )

    def test_the_model_environment_and_uv_must_be_installed(self) -> None:
        """Report missing prerequisites before launching a worker."""
        self.python.unlink()
        code, stderr, calls = self.generate(
            "--input", str(self.work), *self.pair
        )
        equal((code, calls), (1, []))
        equal(
            stderr,
            f"ERROR: The model environment is missing: {self.python}. "
            "Run install.py; see docs/setup.md.\n",
        )
        self.python.touch()
        self.record.unlink()
        empty = self.root / "empty"
        empty.mkdir()
        with patch.dict(os.environ, {"PATH": str(empty)}):
            code, stderr, calls = self.generate(
                "--input", str(self.work), *self.pair
            )
        equal((code, calls), (1, []))
        equal(
            stderr,
            (
                "ERROR: uv was not found. Install it as described in "
                "docs/setup.md.\n"
            ),
        )


class ReferenceTests(_GenerationCase):
    """Check selection and cleanup of handwriting samples."""

    def test_an_explicit_reference_pair_is_used_as_given(self) -> None:
        """Respect explicit sample and transcript paths."""
        self.enter(self.root)
        code, stderr, calls = self.generate(
            "--input",
            str(self.work),
            "--reference",
            "sample.npy",
            "--reference-text",
            "sample.txt",
        )
        equal((code, stderr), (0, ""))
        equal(
            calls[0][0][-4:],
            ["--ref", str(self.sample), "--ref-text", str(self.transcription)],
        )
        self.sample.unlink()
        code, stderr, calls = self.generate(
            "--input", str(self.work), *self.pair
        )
        equal((code, calls), (1, []))
        equal(
            stderr, f"ERROR: Handwriting reference is missing: {self.sample}\n"
        )

    def test_reference_options_must_come_together(self) -> None:
        """Reject a single reference argument."""
        for option in (self.pair[:2], self.pair[2:]):
            code, stderr, calls = self.generate(
                "--input", str(self.work), *option
            )
            equal((code, calls), (1, []))
            equal(
                stderr,
                "ERROR: Pass --reference and --reference-text together.\n",
            )

    def test_the_personal_pair_is_used_when_it_is_complete(self) -> None:
        """Prefer a complete personal reference to the public pair."""
        references = self.root / "references"
        references.mkdir()
        (references / "my_line.npy").touch()
        code, stderr, calls = self.generate(
            "--input", str(self.work)
        )  # without the text there is no pair
        equal((code, calls), (1, []))
        require("No references/my_line" in stderr)
        (references / "my_line.txt").write_text(
            "Мой образец", encoding="utf-8"
        )
        code, stderr, calls = self.generate("--input", str(self.work))
        equal((code, stderr), (0, ""))
        equal(
            calls[0][0][-4:],
            [
                "--ref",
                str(references / "my_line.npy"),
                "--ref-text",
                str(references / "my_line.txt"),
            ],
        )

    def test_the_public_sample_is_used_with_a_temporary_transcription(
        self,
    ) -> None:
        """Clean up the temporary HWR200 transcript after the run."""
        examples = self.root / "model" / "examples"
        examples.mkdir(parents=True)
        (examples / "ref_hwr200.npy").touch()
        (examples / "ref_hwr200.json").write_text(
            json.dumps({"text": "Публичная строка", "writer": "hwr200_w133"}),
            encoding="utf-8",
        )
        seen = []

        def observe(command: list[str]) -> None:
            if "--ref" in command:
                seen.append((
                    command[-3],
                    Path(command[-1]),
                    Path(command[-1]).read_bytes(),
                ))

        code, stderr, calls = self.generate(
            "--input", str(self.work), observe=observe
        )
        equal((code, len(calls)), (0, 2))
        [(sample, transcription, content)] = seen
        equal(sample, str(examples / "ref_hwr200.npy"))
        equal(content, "Публичная строка".encode())  # UTF-8 without BOM
        require(
            not transcription.exists()
        )  # the temporary file lived for the run
        equal(stderr.count("\n"), 1)
        require(
            (
                "No references/my_line.npy and my_line.txt pair was "
                f"found: the public sample {sample} is used."
            )
            in stderr
        )

    def test_a_missing_public_sample_is_an_error(self) -> None:
        """Report a missing fallback sample."""
        examples = self.root / "model" / "examples"
        examples.mkdir(parents=True)
        (examples / "ref_hwr200.npy").touch()
        code, stderr, calls = self.generate("--input", str(self.work))
        equal((code, calls), (1, []))
        equal(
            stderr,
            "ERROR: No references/my_line.npy and my_line.txt pair and no "
            "public "
            "model/examples/ref_hwr200 sample were found. Pass --reference "
            "and --reference-text.\n",
        )
        (examples / "ref_hwr200.json").write_text(
            json.dumps({"writer": "hwr200_w133"}), encoding="utf-8"
        )
        code, stderr, calls = self.generate("--input", str(self.work))
        equal((code, calls), (1, []))
        equal(
            stderr,
            (
                f"ERROR: The public sample {examples / 'ref_hwr200.json'} "
                "has no transcription.\n"
            ),
        )

    def test_messages_with_non_ascii_text_are_written_in_utf8(self) -> None:
        """Preserve non-ASCII diagnostics through UTF-8 streams."""
        streams = [
            io.TextIOWrapper(io.BytesIO(), encoding="cp1251") for _ in range(2)
        ]
        self.replace(sys, "stdout", streams[0])
        self.replace(sys, "stderr", streams[1])
        missing = self.root / "ワーク"  # cannot be written in cp1251 at all
        equal(generate.main(["--input", str(missing), *self.pair]), 1)
        for stream in streams:
            equal(stream.encoding, "utf-8")
            stream.flush()
        equal(streams[0].buffer.getvalue(), b"")
        equal(
            streams[1].buffer.getvalue().decode("utf-8").splitlines(),
            [f"ERROR: Source not found: {missing}"],
        )


class LauncherMonitorTests(unittest.TestCase):
    """Verify worker settings and parent process monitoring."""

    @staticmethod
    def test_scrawler_disable_mkldnn_is_read_from_the_environment() -> None:
        """Read the oneDNN switch from the supplied environment."""
        values = ("1", " true ", "YES", "on", "", "0", "false", "off")
        equal(
            [
                ink_worker.wants_no_mkldnn({"SCRAWLER_DISABLE_MKLDNN": value})
                for value in values
            ],
            [True, True, True, True, False, False, False, False],
        )
        require(not ink_worker.wants_no_mkldnn({}))

    @unittest.skipUnless(
        find_spec("torch"),
        "needs PyTorch, which only the model environment has",
    )
    def test_the_switch_turns_one_dnn_off_in_the_model_process(self) -> None:
        """Disable oneDNN in the worker when requested."""
        torch = import_module("torch")

        self.addCleanup(
            setattr,
            torch.backends.mkldnn,
            "enabled",
            torch.backends.mkldnn.enabled,
        )
        with patch.dict(os.environ, {"SCRAWLER_DISABLE_MKLDNN": "1"}):
            ink_worker.disable_mkldnn_if_requested()
            require(not torch.backends.mkldnn.enabled)
        with patch.dict(os.environ, {"SCRAWLER_DISABLE_MKLDNN": "0"}):
            ink_worker.disable_mkldnn_if_requested()
            require(
                not torch.backends.mkldnn.enabled
            )  # the switch never turns oneDNN back on

    @staticmethod
    def test_a_posix_worker_without_its_launcher_exits_at_once() -> None:
        """Detect a missing POSIX launcher at startup."""
        with (
            patch.object(sys, "platform", "linux"),
            patch("os.getppid", return_value=1),
            raises(SystemExit) as stopped,
        ):
            ink_worker.stop_with_launcher(7)
        equal(
            str(stopped.exception),
            "The handwriting launcher has already exited.",
        )

    @staticmethod
    def test_posix_worker_exits_130_with_launcher() -> None:
        """Exit with status 130 after the monitored parent changes."""
        exited = threading.Event()
        made: list[threading.Thread] = []

        def monitor(
            *, target: Callable[[], None], name: str, daemon: bool
        ) -> threading.Thread:
            made.append(
                threading.Thread(target=target, name=name, daemon=daemon)
            )
            return made[-1]

        with (
            patch.object(sys, "platform", "linux"),
            patch("os.getppid", side_effect=[7, 1]) as parent,
            patch("os._exit", side_effect=lambda _code: exited.set()) as gone,
            patch.object(ink_worker, "Thread", monitor),
        ):
            ink_worker.stop_with_launcher(7)
            require(
                exited.wait(10),
                "the monitor did not notice the new parent process",
            )
        equal(
            [(thread.name, thread.daemon) for thread in made],
            [("Scrawler launcher monitor", True)],
        )
        equal(
            parent.call_count, 2
        )  # one check at the start, one in the thread
        gone.assert_called_once_with(130)

    @unittest.skipUnless(
        os.name == "posix", "only POSIX gives an orphan another parent process"
    )
    @staticmethod
    def test_an_orphaned_posix_worker_process_exits_with_130() -> None:
        """Verify orphan handling with a real POSIX process."""
        with TemporaryDirectory() as directory:
            report = Path(directory) / "exit-code"
            tools = runtime.ROOT / "src"
            started = RUN(
                [
                    sys.executable,
                    "-X",
                    "utf8",
                    "-B",
                    "-c",
                    ORPHAN_LAUNCHER,
                    ORPHAN_WORKER,
                    str(tools),
                    str(report),
                ],
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.PIPE,
                timeout=60,
            )
            equal(started.returncode, 0, started.stderr)
            pid = int(started.stdout.strip())
            require(pid != 0, "the worker did not start")
            try:
                deadline = time.monotonic() + 20
                while not report.exists() and time.monotonic() < deadline:
                    time.sleep(0.1)
                equal(report.read_text() if report.exists() else "", "130")
            finally:
                if (
                    not report.exists()
                ):  # the worker is still asleep: do not leave it behind
                    with contextlib.suppress(ProcessLookupError):
                        os.kill(
                            pid, getattr(signal, "SIGKILL", signal.SIGTERM)
                        )


if __name__ == "__main__":
    unittest.main()
