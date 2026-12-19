"""Exercise the installer offline in a temporary checkout.

Copyright 2026 Scrawler MCP contributors.
"""

import io
import json
import os
import re
import shutil
import sys
import tempfile
import unittest
from collections.abc import Sequence
from importlib import import_module
from pathlib import Path
from typing import override
from unittest.mock import patch

from scrawler_mcp import install, process, runtime
from tests.checks import equal, raises, require

MCP_VENV = "tools/scrawler/mcp/.venv"
INSTALLING = {
    "clone",
    "venv",
    "pip",
    "--site",
    "ci",
}  # command words that install something
STEPS = INSTALLING | {"checkout"}
TWO_WEIGHTS = "ckpt/a.pt\nckpt/b.pt\n"


def make_link(target: Path, link: Path) -> None:
    """Create a symlink or a Windows junction.

    Raises:
        OSError: The link could not be created.

    """
    try:
        Path(link).symlink_to(target, target_is_directory=True)
    except OSError:
        if sys.platform != "win32":
            raise
        windows = import_module("_winapi")
        if not hasattr(windows, "CreateJunction"):
            raise
        windows.CreateJunction(str(target), str(link))


class Machine:
    """Record installer commands on a simulated computer."""

    def __init__(self, root: Path) -> None:
        """Prepare a command log and default program responses."""
        self.root = root
        self.commands, self.options = [], []
        self.programs = {
            name: str(root / "bin" / name) for name in install.PROGRAMS
        }
        self.installed = (
            set()
        )  # interpreters that have their dependencies, and "mathjax"
        self.missing = ""  # what the weight check prints
        self.arrives = True  # whether a download brings the weights
        self.commit, self.cuda_build = install.MODEL_COMMIT, None
        self.failing, self.refused = (
            set(),
            set(),
        )  # command words that exit 1, program paths that cannot start

    @staticmethod
    def create(path: Path) -> None:
        """Create an empty file and its parent directories."""
        path.parent.mkdir(parents=True, exist_ok=True)
        path.touch()

    def checkout(
        self,
        *,
        model: bool = True,
        environments: Sequence[str] = ("model/.venv", MCP_VENV),
    ) -> None:
        """Simulate a checkout and its installed environments."""
        self.create(self.root / "tools/scrawler/mcp_server.py")
        if model:
            self.create(self.root / "model/.git")
        for folder in environments:
            python = runtime.environment_python(self.root / folder)
            self.create(python)
            self.installed.add(str(python))
        self.installed.add("mathjax")

    def run(
        self, command: process.Command, **options: object
    ) -> process.CompletedProcess:
        """Record a command and simulate its effect.

        Returns:
            The simulated exit code and output.

        Raises:
            ValueError: The requested executable refuses arguments.

        """
        command = [os.fspath(part) for part in command]
        self.commands.append(command)
        self.options.append(options)
        if command[0] in self.refused:
            msg = "batch files are not started with arguments"
            raise ValueError(msg)
        if self.failing & set(command) or (
            "[mcp]" in self.failing and command[-1].endswith("[mcp]")
        ):
            return process.CompletedProcess(command, 1, "", "")
        return self._respond(command)

    def _respond(self, command: list[str]) -> process.CompletedProcess:
        stdout, code = "", 0
        if "rev-parse" in command:
            stdout = self.commit + "\n"
        elif "clone" in command:
            self.create(Path(command[-1]) / ".git")
        elif "venv" in command:
            self.create(runtime.environment_python(Path(command[-1])))
        elif "pip" in command:
            self.installed.add(command[command.index("--python") + 1])
        elif "ci" in command:
            self.installed.add("mathjax")
        elif "--site" in command and self.arrives:
            self.missing = ""
        elif "-c" in command:
            stdout, code = self.probe(
                command[command.index("-c") + 1], command[0]
            )
        elif "-e" in command:
            code = 0 if "mathjax" in self.installed else 1
        return process.CompletedProcess(command, code, stdout, "")

    def probe(self, code: str, program: str) -> tuple[str, int]:
        """Simulate interpreter and dependency checks.

        Returns:
            Standard output and an exit status.

        """
        if code == install.CHECK_WEIGHTS:
            return self.missing, 0
        if code == install.TORCH_BUILD:
            build = {
                "torch_version": "2.9.1+cpu",
                "cuda_available": False,
                "cuda_build": self.cuda_build,
                "mps_available": True,
            }
            return json.dumps(
                build
            ) + "\n", 0 if program in self.installed else 1
        if code in {install.MODEL_MODULES, install.CHECK_MCP}:
            return "", 0 if program in self.installed else 1
        return "", 0  # the environment check and the export check

    def main(self, *options: str) -> tuple[int, str, str]:
        """Run the installer against the simulated file system.

        Returns:
            Exit status and the captured output streams.

        """
        out, err = io.StringIO(), io.StringIO()
        record = self.root / ".scrawler-install.json"
        with (
            patch.object(runtime, "ROOT", self.root),
            patch.object(runtime, "INSTALL_RECORD", record),
            patch.object(install, "run", self.run),
            patch.object(shutil, "which", self.programs.get),
            patch.object(sys, "stdout", out),
            patch.object(sys, "stderr", err),
        ):
            code = install.main(list(options))
        return code, out.getvalue(), err.getvalue()


class TemporaryFolder(unittest.TestCase):
    """Isolate each installation in a temporary directory."""

    @override
    def setUp(self) -> None:
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name).resolve()


class ArgumentsTest(TemporaryFolder):
    """Check installer options."""

    @staticmethod
    def test_defaults_and_flags() -> None:
        """Check installer defaults and explicit flags."""
        args = install.parse_arguments([])
        equal(
            (args.torch_backend, args.check_only, args.json),
            ("auto", False, False),
        )
        args = install.parse_arguments([
            "--torch-backend",
            "cpu",
            "--check-only",
            "--json",
        ])
        equal(
            (args.torch_backend, args.check_only, args.json),
            ("cpu", True, True),
        )

    def test_other_backends_and_unknown_options_are_rejected(self) -> None:
        """Reject unknown arguments and unsupported backends."""
        for argv in (
            ["--torch-backend", "cuda"],
            ["--backend", "cpu"],
            ["--check-only=x"],
        ):
            with self.subTest(argv=argv):
                err = io.StringIO()
                with (
                    patch.object(sys, "stderr", err),
                    raises(SystemExit) as stopped,
                ):
                    install.parse_arguments(argv)
                equal(stopped.exception.code, 2)
                require(
                    (
                        "usage: install.py [-h] [--torch-backend "
                        "{auto,cpu}] [--check-only] [--json]"
                    )
                    in err.getvalue()
                )
                require("install.py: error:" in err.getvalue())


class RecordTest(TemporaryFolder):
    """Verify program lookup and persistence."""

    def test_record_round_trip_and_tool_path_prefer_a_recorded_file_then_path(
        self,
    ) -> None:
        """Prefer a working recorded tool over a PATH match."""
        record = self.root / ".scrawler-install.json"
        equal(runtime.installed_tools(record), {})
        suffix = ".exe" if os.name == "nt" else ""
        uv, node = (
            self.root / "tools" / (name + suffix) for name in ("uv", "node")
        )
        for program in (uv, node):
            program.parent.mkdir(exist_ok=True)
            program.touch()
            program.chmod(0o755)
        install.write_record(
            record, install.MODEL_COMMIT, {"uv": uv, "node": node}
        )
        tools = {"uv": str(uv), "node": str(node)}
        equal(
            json.loads(record.read_text(encoding="utf-8")),
            {"model_commit": install.MODEL_COMMIT, "tools": tools},
        )
        require(
            '\n  "model_commit"' in record.read_text(encoding="utf-8")
        )  # json.dumps(..., indent=2)
        equal(runtime.installed_tools(record), {"uv": uv, "node": node})
        equal(
            runtime.tool_path("uv", record), str(uv)
        )  # the recorded file before PATH
        equal(runtime.tool_path("node", record), str(node))
        equal(
            runtime.tool_path("npm", record), shutil.which("npm")
        )  # never recorded
        uv.unlink()
        equal(
            runtime.tool_path("uv", record), shutil.which("uv")
        )  # gone: PATH again
        record.write_text("{not json", encoding="utf-8")
        equal(
            (runtime.installed_tools(record), runtime.tool_path("uv", record)),
            ({}, shutil.which("uv")),
        )  # a damaged record is no record

    def test_programs_come_from_the_record_then_from_path_as_absolute_paths(
        self,
    ) -> None:
        """Resolve both recorded and discovered paths absolutely."""
        record = self.root / ".scrawler-install.json"
        on_path = {
            name: str(self.root / "bin" / name) for name in install.PROGRAMS
        }
        with patch.object(shutil, "which", on_path.get):
            programs, gone = install.find_programs(record)
            equal(
                programs,
                {name: Path(on_path[name]) for name in install.PROGRAMS},
            )
            equal(gone, [])
            uv, node = (
                self.root / "recorded" / name for name in ("uv", "node")
            )
            for program in (uv, node):
                program.parent.mkdir(exist_ok=True)
                program.touch()
                program.chmod(0o755)
            install.write_record(
                record, install.MODEL_COMMIT, {"uv": uv, "node": node}
            )
            programs, gone = install.find_programs(record)
            equal((programs["uv"], programs["node"], gone), (uv, node, []))
            uv.unlink()
            programs, gone = install.find_programs(record)
            equal((programs["uv"], gone), (Path(on_path["uv"]), [("uv", uv)]))
            on_path["git"] = (
                "git"  # a relative PATH entry becomes an absolute location
            )
            equal(install.find_programs(record)[0]["git"], Path.cwd() / "git")
            del on_path["git"]
            with raises(
                install.InstallError,
                "^Required command 'git' was not found in PATH\\. "
                "See docs/setup.md, then open a new terminal window\\.$",
            ):
                install.find_programs(record)


class StagingTest(TemporaryFolder):
    """Protect existing files during checkout and cleanup."""

    @override
    def setUp(self) -> None:
        super().setUp()
        self.project = self.root / "project"
        self.project.mkdir()

    @staticmethod
    def fill(folder: Path) -> Path:
        """Create a directory with a read-only Git object.

        Returns:
            The fixture directory.

        """
        (folder / "objects").mkdir(parents=True)
        (folder / "objects" / "pack").write_bytes(b"pack")
        (folder / "objects" / "pack").chmod(0o444)
        return folder

    def test_only_a_real_folder_directly_inside_the_project_is_removed(
        self,
    ) -> None:
        """Restrict staging cleanup to children of the checkout."""
        inside = self.fill(self.project / (".scrawler-model-" + "a" * 32))
        require(install.remove_staging(inside, self.project))
        require(not inside.exists())
        kept = (
            self.fill(
                self.root / "elsewhere" / (".scrawler-model-" + "b" * 32)
            ),
            self.fill(
                self.project / "nested" / (".scrawler-model-" + "c" * 32)
            ),
        )
        for folder in kept:
            require(not install.remove_staging(folder, self.project))
            require(folder.exists())
        a_file = self.project / (
            ".scrawler-model-" + "d" * 32
        )  # a file is not a clone in progress
        a_file.touch()
        require(not install.remove_staging(a_file, self.project))
        require(a_file.is_file())
        require(
            not (
                install.remove_staging(
                    self.project / (".scrawler-model-" + "e" * 32),
                    self.project,
                )
            )
        )

    def test_a_link_to_another_folder_is_never_followed(self) -> None:
        """Protect the destination of a directory link."""
        payload = self.root / "elsewhere"
        (payload / "keep").mkdir(parents=True)
        staging = self.project / (".scrawler-model-" + "f" * 32)
        make_link(payload, staging)
        require(not install.remove_staging(staging, self.project))
        require((payload / "keep").is_dir())
        require(staging.exists())


class ParsingTest(TemporaryFolder):
    """Validate individual environment probes."""

    @staticmethod
    def test_missing_weights_are_the_nonempty_lines_of_the_check() -> None:
        """Ignore blank lines in the weight probe."""
        equal(
            install.parse_missing_weights("a.pt\n\n b.pt \r\n\n"),
            ["a.pt", "b.pt"],
        )
        equal(install.parse_missing_weights(""), [])

    def test_weight_check_lists_missing_and_empty_files_of_a_fake_downloader(
        self,
    ) -> None:
        """Detect absent and empty weights using a local manifest."""
        model = self.root / "model"
        model.mkdir()
        (model / "download_weights.py").write_text(
            'WRITER = ["a.pt", "b.pt"]\nSITE = ["sub/c.pt"]\n',
            encoding="utf-8",
        )
        (model / "a.pt").write_bytes(b"weights")
        (model / "b.pt").touch()
        equal(
            install.missing_weights(
                sys.executable, model / "download_weights.py", "Failed"
            ),
            [str(model / "b.pt"), str(model / "sub" / "c.pt")],
        )

    def test_torch_build_comes_from_the_last_line_of_the_probe(self) -> None:
        """Parse the final probe line after diagnostic output."""
        build = {
            "torch_version": "2.9.1",
            "cuda_available": True,
            "cuda_build": "12.8",
            "mps_available": False,
        }
        text = "warning\n" + json.dumps(dict(build, extra=1)) + "\n"
        with patch.object(
            install,
            "run",
            return_value=process.CompletedProcess([], 0, text, ""),
        ) as run:
            equal(install.torch_build("python"), build)
        equal(
            run.call_args.args[0],
            ["python", "-I", "-B", "-c", install.TORCH_BUILD],
        )
        for stdout in ("", "[]", "{}"):
            with (
                self.subTest(stdout=stdout),
                patch.object(
                    install,
                    "run",
                    return_value=process.CompletedProcess([], 0, stdout, ""),
                ),
                raises(
                    install.InstallError,
                    "^Could not read the PyTorch build information",
                ),
            ):
                install.torch_build("python")
        with (
            patch.object(
                install,
                "run",
                return_value=process.CompletedProcess([], 1, "", ""),
            ),
            raises(
                install.InstallError,
                "^Could not load Scrawler-open Python dependencies\\. "
                "See docs/setup.md \\(exit 1\\)\\.$",
            ),
        ):
            install.torch_build("python")

    @staticmethod
    def test_default_xet_off_for_weights_download() -> None:
        """Respect explicit Xet settings when downloading weights."""
        equal(
            install.download_environment({"A": "1"}),
            {"A": "1", "HF_HUB_DISABLE_XET": "1"},
        )
        require(
            install.download_environment({"HF_HUB_DISABLE_XET": "0"}) is None
        )

    def test_windows_npm_shim_can_be_started_through_node(self) -> None:
        """Resolve a Windows npm shim to its Node.js entry point."""
        node = self.root / "node"
        npm = self.root / "npm" / "npm.cmd"
        script = npm.parent / "node_modules" / "npm" / "bin" / "npm-cli.js"
        call = [str(npm), "--prefix", "mathjax", "ci"]
        require(
            install.batch_fallback(call, node) is None
        )  # npm-cli.js is not there
        script.parent.mkdir(parents=True)
        script.touch()
        equal(
            install.batch_fallback(call, node),
            [str(node), str(script), "--prefix", "mathjax", "ci"],
        )
        require(
            install.batch_fallback([str(npm.with_name("npm")), "ci"], node)
            is None
        )  # not a batch file

    @staticmethod
    def test_probes_are_valid_python_and_cover_the_ps1_checks() -> None:
        """Compile the embedded checks and verify their imports."""
        for snippet in (
            install.CHECK_VENV,
            install.MODEL_MODULES,
            install.TORCH_BUILD,
            install.CHECK_WEIGHTS,
            install.CHECK_MCP,
            install.CHECK_EXPORT,
        ):
            compile(snippet, "<probe>", "exec")
        require(install.TORCH_BUILD.startswith(install.MODEL_MODULES))
        require(
            (
                "cuda_build=torch.version.cuda, "
                "mps_available=torch.backends.mps.is_available()"
            )
            in install.TORCH_BUILD
        )
        equal(
            install.CHECK_VENV,
            "import os, sys; sys.exit(0 if sys.version_info[:2] == (3, 12) "
            "and sys.prefix != sys.base_prefix and "
            "os.path.samefile(sys.prefix, sys.argv[1]) else 1)",
        )
        require(
            "for name in manifest['WRITER'] + manifest['SITE']"
            in install.CHECK_WEIGHTS
        )

    def test_result_has_the_documented_shape_and_ascii_json(self) -> None:
        """Check JSON fields and escaping for non-ASCII paths."""
        build = {
            "torch_version": "2.9.1+cu128",
            "cuda_available": True,
            "cuda_build": "12.8",
            "mps_available": False,
        }
        folder = self.root / "инструменты"
        uv, node, python, server = (
            folder / name for name in ("uv", "node", "python", "mcp_server.py")
        )
        result = install.result_document(
            build, {"uv": uv, "node": node}, python, server
        )
        equal(
            list(result),
            [
                "status",
                "model_commit",
                "weights_terms",
                "torch_version",
                "cuda_available",
                "cuda_build",
                "mps_available",
                "tools",
                "mcp",
            ],
        )
        equal(
            result["mcp"],
            {
                "command": str(python),
                "args": [str(server)],
                "working_directory": str(runtime.ROOT),
            },
        )
        equal(
            (result["status"], result["weights_terms"]),
            ("ready", install.WEIGHTS_URL),
        )
        equal(
            {key: value for key, value in result.items() if key in build},
            build,
        )
        text = json.dumps(result, indent=2)
        text.encode("ascii")
        equal(json.loads(text)["tools"], {"uv": str(uv), "node": str(node)})
        lines = install.summary(result).splitlines()
        equal(len(lines), 4)
        equal(
            lines[0],
            (
                "Scrawler is ready. PyTorch 2.9.1+cu128, CUDA available "
                "True, MPS available False."
            ),
        )
        equal(lines[1], f"Scrawler-open weight terms: {install.WEIGHTS_URL}")
        equal(lines[3], f'"{python}" "{server}"')


class ProcessTest(TemporaryFolder):
    """Exercise real child interpreters and output streams."""

    def test_probes_report_the_exit_code_the_output_and_a_missing_program(
        self,
    ) -> None:
        """Distinguish child failures from missing executables."""
        equal(
            install.output([sys.executable, "-c", "print('ok')"], "Failed"),
            "ok\n",
        )
        require(install.succeeded([sys.executable, "-c", "pass"]))
        require(
            not (
                install.succeeded([
                    sys.executable,
                    "-c",
                    "raise SystemExit(3)",
                ])
            )
        )
        with raises(install.InstallError, "^Failed \\(exit 3\\)\\.$"):
            install.output(
                [sys.executable, "-c", "raise SystemExit(3)"], "Failed"
            )
        with raises(install.InstallError, "^Failed \\(exit 2\\)\\.$"):
            install.step(
                [sys.executable, "-c", "raise SystemExit(2)"], "Failed"
            )
        missing = str(self.root / "no-such-program")
        require(not install.succeeded([missing]))
        with raises(install.NotStartedError) as stopped:
            install.step([missing], "Failed")
        require(isinstance(stopped.exception, install.InstallError))
        require(re.search(r"^Failed \(.+\)\.$", str(stopped.exception)))

    def test_installation_step_output_goes_to_stderr(self) -> None:
        """Reserve standard output for the installation result."""
        with (
            (self.root / "stderr.log").open("w", encoding="utf-8") as handle,
            patch.object(sys, "stderr", handle),
        ):
            install.step([sys.executable, "-c", "print('progress')"], "Failed")
        equal(
            (self.root / "stderr.log").read_text(encoding="utf-8"),
            "progress\n",
        )

    def test_environment_check_accepts_only_the_interpreters_own_3_12_venv(
        self,
    ) -> None:
        """Check the interpreter belongs to this Python 3.12 env."""
        command = [sys.executable, "-I", "-B", "-c", install.CHECK_VENV]
        equal(
            install.succeeded([*command, sys.prefix]),
            sys.prefix != sys.base_prefix,
        )
        require(not install.succeeded([*command, self.root]))

    def test_report_errors_on_stderr_and_exit_one(
        self,
    ) -> None:
        """Keep error output on a single diagnostic line."""
        out, err = io.StringIO(), io.StringIO()
        server = self.root / "tools/scrawler/mcp_server.py"
        with (
            patch.object(runtime, "ROOT", self.root),
            patch.object(
                runtime, "INSTALL_RECORD", self.root / ".scrawler-install.json"
            ),
            patch.object(sys, "stdout", out),
            patch.object(sys, "stderr", err),
        ):
            equal(install.main(["--json"]), 1)
            equal(install.main([]), 1)
            with patch.object(
                install, "install", side_effect=KeyboardInterrupt
            ):
                equal(install.main([]), 130)
        equal(out.getvalue(), "")
        equal(
            err.getvalue().splitlines(),
            2
            * [
                (
                    f"ERROR: MCP server is missing at '{server}'. "
                    "Use a complete checkout of the Scrawler pipeline."
                )
            ],
        )
        require(not (self.root / ".scrawler-install.json").exists())


class SimulatedInstallationTest(TemporaryFolder):
    """Run complete installations with simulated dependencies."""

    def machine(self, name: str, **state: object) -> Machine:
        """Prepare a fresh machine with selected failures.

        Returns:
            A machine rooted in the test folder.

        """
        machine = Machine(self.root / name)
        machine.root.mkdir()
        for attribute, value in state.items():
            setattr(machine, attribute, value)
        return machine

    @staticmethod
    def ran(machine: Machine, *words: str) -> list[list[str]]:
        """Find commands containing all requested arguments.

        Returns:
            Matching calls in execution order.

        """
        return [
            command
            for command in machine.commands
            if all(word in command for word in words)
        ]

    def test_check_only_verifies_a_complete_installation_and_changes_nothing(
        self,
    ) -> None:
        """Avoid writes when verifying a complete installation."""
        machine = self.machine("check")
        machine.checkout()
        before = sorted(str(path) for path in machine.root.rglob("*"))
        code, out, err = machine.main("--check-only", "--json")
        equal((code, err), (0, ""))
        python = runtime.environment_python(machine.root / MCP_VENV)
        model_python = runtime.environment_python(machine.root / "model/.venv")
        server = str(machine.root / "tools/scrawler/mcp_server.py")
        equal(
            json.loads(out),
            {
                "status": "ready",
                "model_commit": install.MODEL_COMMIT,
                "weights_terms": install.WEIGHTS_URL,
                "torch_version": "2.9.1+cpu",
                "cuda_available": False,
                "cuda_build": None,
                "mps_available": True,
                "tools": {
                    "uv": machine.programs["uv"],
                    "node": machine.programs["node"],
                },
                "mcp": {
                    "command": str(python),
                    "args": [server],
                    "working_directory": str(machine.root),
                },
            },
        )
        probed = [command[0] for command in machine.commands]
        equal(
            (probed[0], probed[-2]),
            (machine.programs["git"], machine.programs["node"]),
        )
        equal(
            (probed.count(str(model_python)), probed.count(str(python))),
            (3, 2),
        )
        require(
            not (
                any(INSTALLING & set(command) for command in machine.commands)
            )
        )
        require(not (machine.root / ".scrawler-install.json").exists())
        equal(sorted(str(path) for path in machine.root.rglob("*")), before)
        code, out, err = machine.main("--check-only")
        equal((code, err), (0, ""))
        equal(
            out.splitlines()[0],
            "Scrawler is ready. PyTorch 2.9.1+cpu, CUDA available False, "
            "MPS available True.",
        )
        equal(out.splitlines()[-1], f'"{python}" "{server}"')

    def test_second_run_refreshes_mcp_and_record_only(
        self,
    ) -> None:
        """Reuse working components on a second installation."""
        machine = self.machine("again")
        machine.checkout()
        code, out, err = machine.main("--json")
        equal((code, err), (0, ""))
        require(
            not (
                any(
                    (INSTALLING - {"pip"}) & set(command)
                    for command in machine.commands
                )
            )
        )
        uv = machine.programs["uv"]
        python = runtime.environment_python(machine.root / MCP_VENV)
        equal(
            self.ran(machine, "pip", "install"),
            [
                [
                    uv,
                    "pip",
                    "install",
                    "--python",
                    str(python),
                    "--editable",
                    f"{machine.root}[mcp]",
                ]
            ],
        )
        equal(
            self.ran(machine, "python", "-c"),
            [[uv, *runtime.EXPORT, "python", "-c", install.CHECK_EXPORT]],
        )
        record = machine.root / ".scrawler-install.json"
        tools = {
            "uv": machine.programs["uv"],
            "node": machine.programs["node"],
        }
        equal(
            json.loads(record.read_text(encoding="utf-8")),
            {"model_commit": install.MODEL_COMMIT, "tools": tools},
        )
        equal(
            runtime.installed_tools(record),
            {name: Path(path) for name, path in tools.items()},
        )
        equal(json.loads(out)["tools"], tools)

    def _verify_clone(self, machine: Machine) -> None:
        root, programs = machine.root, machine.programs
        clone, checkout = (
            self.ran(machine, "clone")[0],
            self.ran(machine, "checkout")[0],
        )
        staging = Path(clone[-1])
        equal(staging.parent, root)
        require(re.search(r"^\.scrawler-model-[0-9a-f]{32}$", staging.name))
        equal(
            clone,
            [
                programs["git"],
                "clone",
                "--no-checkout",
                install.MODEL_URL,
                str(staging),
            ],
        )
        equal(
            checkout,
            [
                programs["git"],
                "-C",
                str(staging),
                "checkout",
                "--detach",
                install.MODEL_COMMIT,
            ],
        )
        require(
            (root / "model/.git").is_file()
        )  # the staging folder became model/
        equal(
            [
                path.name
                for path in root.iterdir()
                if path.name.startswith(".scrawler-model-")
            ],
            [],
        )

    def test_a_fresh_machine_gets_every_step_of_install_ps1_in_order(
        self,
    ) -> None:
        """Verify command order and arguments for a fresh checkout."""
        machine = self.machine("fresh", missing=TWO_WEIGHTS)
        machine.create(machine.root / "tools/scrawler/mcp_server.py")
        code, out, err = machine.main("--json", "--torch-backend", "cpu")
        equal(
            (code, err),
            (
                0,
                "Downloading noncommercial Scrawler-open weights. Terms: "
                + install.WEIGHTS_URL
                + "\n",
            ),
        )
        equal(
            [
                next(iter(STEPS & set(command)))
                for command in machine.commands
                if STEPS & set(command)
            ],
            [
                "clone",
                "checkout",
                "venv",
                "venv",
                "pip",
                "--site",
                "ci",
                "pip",
            ],
        )
        root, programs = machine.root, machine.programs
        model_venv, mcp_venv = root / "model/.venv", root / MCP_VENV
        model_python, mcp_python = (
            runtime.environment_python(model_venv),
            runtime.environment_python(mcp_venv),
        )
        mathjax = root / "model/tools/mathjax"
        self._verify_clone(machine)
        equal(
            self.ran(machine, "venv"),
            [
                [
                    programs["uv"],
                    "venv",
                    "--python",
                    "3.12",
                    "--managed-python",
                    str(venv),
                ]
                for venv in (model_venv, mcp_venv)
            ],
        )
        equal(
            self.ran(machine, "--torch-backend"),
            [
                [
                    programs["uv"],
                    "pip",
                    "install",
                    "--python",
                    str(model_python),
                    "--torch-backend",
                    "cpu",
                    "-r",
                    str(root / "model/requirements.txt"),
                    "--editable",
                    str(root),
                ]
            ],
        )
        (download,) = self.ran(machine, "--site")
        equal(
            download,
            [
                str(model_python),
                "-B",
                "-X",
                "utf8",
                str(root / "model/download_weights.py"),
                "--site",
            ],
        )
        environments = [options.get("env") for options in machine.options]
        equal(
            [env is not None for env in environments],
            [command == download for command in machine.commands],
        )
        equal(
            environments[machine.commands.index(download)],
            {**os.environ, install.XET: "1"},
        )
        equal(
            sum(
                install.CHECK_WEIGHTS in command
                for command in machine.commands
            ),
            2,
        )  # before and after
        equal(
            self.ran(machine, "--prefix"),
            [[programs["npm"], "--prefix", str(mathjax), "ci"]],
        )
        equal(
            self.ran(machine, f"{root}[mcp]"),
            [
                [
                    programs["uv"],
                    "pip",
                    "install",
                    "--python",
                    str(mcp_python),
                    "--editable",
                    f"{machine.root}[mcp]",
                ]
            ],
        )
        self._verify_runtime(machine, out, mathjax)

    def _verify_runtime(
        self, machine: Machine, out: str, mathjax: Path
    ) -> None:
        root, programs = machine.root, machine.programs
        mathjax_file = str(mathjax / "node_modules/mathjax-full/js/mathjax.js")
        checks = self.ran(machine, "-e")
        equal(
            checks,
            2
            * [[programs["node"], "-e", install.CHECK_MATHJAX, mathjax_file]],
        )
        tools = {"uv": programs["uv"], "node": programs["node"]}
        equal(json.loads(out)["tools"], tools)
        equal(
            runtime.installed_tools(root / ".scrawler-install.json"),
            {name: Path(path) for name, path in tools.items()},
        )

    def test_a_users_xet_setting_is_left_to_the_download(self) -> None:
        """Forward an explicit Xet setting unchanged."""
        machine = self.machine("xet", missing="ckpt/a.pt\n")
        machine.create(machine.root / "tools/scrawler/mcp_server.py")
        with patch.dict(os.environ, {install.XET: "0"}):
            code, _out, err = machine.main("--json")
        equal(code, 0, err)
        (download,) = self.ran(machine, "--site")
        require(
            machine.options[machine.commands.index(download)].get("env")
            is None
        )

    def test_expected_failures_are_one_line_on_stderr_with_exit_code_1(
        self,
    ) -> None:
        """Check the exit status and message for each failed stage."""

        def server(machine: Machine) -> None:
            machine.create(machine.root / "tools/scrawler/mcp_server.py")

        def complete(machine: Machine, without: tuple[str, ...] = ()) -> None:
            """Install everything except the specified components."""
            machine.checkout()
            for item in without:
                machine.installed.discard(
                    "mathjax"
                    if item == "mathjax"
                    else str(runtime.environment_python(machine.root / item))
                )

        model, model_venv, mcp_venv = "model", "model/.venv", MCP_VENV

        def cpu(m: Machine) -> str:
            return (
                "The existing model environment uses a CUDA build of "
                "PyTorch. For a CPU-only build, "
                f"move '{m.root / model_venv}' aside and rerun with "
                "--torch-backend cpu."
            )

        rows = [
            (
                "wrong commit",
                ("--check-only", "--json"),
                {"commit": "0" * 40},
                complete,
                (),
                lambda m: (
                    f"Scrawler-open at '{m.root / model}' is at {'0' * 40}. "
                    f"Expected {install.MODEL_COMMIT}. "
                    "Move the existing checkout aside or select the "
                    "expected commit yourself."
                ),
            ),
            (
                "weights missing in a check",
                ("--check-only", "--json"),
                {"missing": TWO_WEIGHTS},
                complete,
                (),
                lambda _m: (
                    "Required weight files are missing or empty: ckpt/a.pt, "
                    "ckpt/b.pt. "
                    "Run install.py to download them."
                ),
            ),
            (
                "CUDA build in a CPU check",
                ("--check-only", "--torch-backend", "cpu", "--json"),
                {"cuda_build": "12.8"},
                complete,
                (),
                cpu,
            ),
            (
                "no model in a check",
                ("--check-only", "--json"),
                {},
                server,
                (),
                lambda m: (
                    f"Scrawler-open is missing at '{m.root / model}'. "
                    "Run install.py."
                ),
            ),
            (
                "a folder that is no checkout",
                ("--json",),
                {},
                lambda m: (server(m), (m.root / model).mkdir()),
                (),
                lambda m: (
                    "Expected a Scrawler-open checkout at "
                    f"'{m.root / model}'. "
                    "Move the existing path aside before installing."
                ),
            ),
            (
                "no MCP environment in a check",
                ("--check-only", "--json"),
                {},
                lambda m: m.checkout(environments=(model_venv,)),
                (),
                lambda m: (
                    "Python environment is missing at "
                    f"'{m.root / mcp_venv}'. Run install.py."
                ),
            ),
            (
                "a folder that is no environment",
                ("--json",),
                {},
                lambda m: (
                    m.checkout(environments=()),
                    (m.root / model_venv).mkdir(),
                ),
                (),
                lambda m: (
                    f"The existing path '{m.root / model_venv}' is not a "
                    "usable Python 3.12 virtual "
                    "environment. Move it aside and rerun install.py."
                ),
            ),
            (
                "PyTorch does not import in a check",
                ("--check-only", "--json"),
                {},
                lambda m: complete(m, (model_venv,)),
                (),
                lambda _m: (
                    "Could not load Scrawler-open Python dependencies. "
                    "See docs/setup.md (exit 1)."
                ),
            ),
            (
                "MathJax missing in a check",
                ("--check-only", "--json"),
                {},
                lambda m: complete(m, ("mathjax",)),
                (),
                lambda _m: (
                    "MathJax is unavailable. Run install.py to install "
                    "it (exit 1)."
                ),
            ),
            (
                "MCP dependencies missing in a check",
                ("--check-only", "--json"),
                {},
                lambda m: complete(m, (mcp_venv,)),
                (),
                lambda _m: (
                    "Could not load MCP server dependencies. Run "
                    "install.py to install them (exit 1)."
                ),
            ),
            (
                "weights still missing after the download",
                ("--json",),
                {"missing": TWO_WEIGHTS, "arrives": False},
                complete,
                (),
                lambda _m: (
                    "Required weight files are missing or empty: ckpt/a.pt, "
                    "ckpt/b.pt. "
                    "Run install.py to download them."
                ),
            ),
            (
                "download fails",
                ("--json",),
                {"missing": TWO_WEIGHTS},
                complete,
                ("--site",),
                lambda _m: (
                    "Could not download Scrawler-open weights (exit 1)."
                ),
            ),
            (
                "version unreadable",
                ("--check-only", "--json"),
                {},
                complete,
                ("rev-parse",),
                lambda m: (
                    "Could not read the Scrawler-open version at "
                    f"'{m.root / model}' (exit 1)."
                ),
            ),
            (
                "clone fails",
                ("--json",),
                {},
                server,
                ("clone",),
                lambda _m: "Could not clone Scrawler-open (exit 1).",
            ),
            (
                "checkout fails",
                ("--json",),
                {},
                server,
                ("checkout",),
                lambda _m: (
                    "Could not check out Scrawler-open at "
                    f"{install.MODEL_COMMIT} (exit 1)."
                ),
            ),
            (
                "environment creation fails",
                ("--json",),
                {},
                server,
                ("venv",),
                lambda m: (
                    "Could not create the Python 3.12 environment at "
                    f"'{m.root / model_venv}' (exit 1)."
                ),
            ),
            (
                "model dependencies fail",
                ("--json",),
                {},
                lambda m: complete(m, (model_venv,)),
                ("--torch-backend",),
                lambda _m: (
                    "Could not install Scrawler-open Python "
                    "dependencies (exit 1)."
                ),
            ),
            (
                "MathJax installation fails",
                ("--json",),
                {},
                lambda m: complete(m, ("mathjax",)),
                ("ci",),
                lambda _m: "Could not install MathJax (exit 1).",
            ),
            (
                "MCP dependencies fail",
                ("--json",),
                {},
                complete,
                ("[mcp]",),
                lambda _m: (
                    "Could not install MCP server dependencies (exit 1)."
                ),
            ),
            (
                "export probe fails",
                ("--json",),
                {},
                complete,
                (install.CHECK_EXPORT,),
                lambda _m: (
                    "Could not prepare PDF export dependencies (exit 1)."
                ),
            ),
        ]
        downloading = (
            "Downloading noncommercial Scrawler-open weights. Terms: "
            f"{install.WEIGHTS_URL}"
        )
        for index, (
            name,
            options,
            state,
            fixture,
            failing,
            expected,
        ) in enumerate(rows):
            with self.subTest(name=name):
                machine = self.machine(f"failure{index}", **state)
                machine.failing = set(failing)
                fixture(machine)
                code, out, err = machine.main(*options)
                equal((code, out), (1, ""))
                # The line about the download is progress on stderr, not
                # part of the error.
                equal(
                    err.splitlines(),
                    [downloading]
                    * any("--site" in command for command in machine.commands)
                    + ["ERROR: " + expected(machine)],
                )
                require(
                    not (machine.root / ".scrawler-install.json").exists()
                )  # written only at the very end
                equal(
                    [
                        path.name
                        for path in machine.root.iterdir()
                        if path.name.startswith(".scrawler-model-")
                    ],
                    [],
                )
                if name in {"clone fails", "checkout fails"}:
                    equal(
                        [path.name for path in machine.root.iterdir()],
                        ["tools"],
                    )  # staging removed
                if name in {
                    "download fails",
                    "weights still missing after the download",
                }:
                    equal(len(self.ran(machine, "--site")), 1)

    def test_a_cuda_build_stops_a_cpu_installation_before_anything_is_changed(
        self,
    ) -> None:
        """Reject a conflicting CUDA build before making changes."""
        machine = self.machine("cuda", cuda_build="12.8", missing=TWO_WEIGHTS)
        machine.checkout()
        code, out, err = machine.main("--torch-backend", "cpu", "--json")
        equal((code, out), (1, ""))
        equal(
            err,
            "ERROR: The existing model environment uses a CUDA build of "
            "PyTorch. For a CPU-only "
            f"build, move '{machine.root / 'model/.venv'}' aside and rerun "
            "with "
            "--torch-backend cpu.\n",
        )
        require(
            not (
                any(INSTALLING & set(command) for command in machine.commands)
            )
        )

    def test_a_gone_recorded_program_is_reported_and_replaced(self) -> None:
        """Replace a missing tool only during installation."""
        machine = self.machine("gone")
        machine.checkout()
        node = Path(machine.programs["node"])  # the recorded node still starts
        machine.create(node)
        node.chmod(0o755)
        record = machine.root / ".scrawler-install.json"
        moved = machine.root / "moved" / "uv"
        install.write_record(
            record,
            install.MODEL_COMMIT,
            {"uv": moved, "node": Path(machine.programs["node"])},
        )
        before = record.read_text(encoding="utf-8")
        code, out, err = machine.main("--check-only", "--json")
        equal(
            (code, err),
            (
                0,
                (
                    f"WARNING: the recorded uv at '{moved}' is gone. "
                    f"Run install.py to update '{record}'.\n"
                ),
            ),
        )
        equal(
            record.read_text(encoding="utf-8"), before
        )  # a check never writes the record
        equal(
            json.loads(out)["tools"],
            {"uv": machine.programs["uv"], "node": machine.programs["node"]},
        )
        code, out, err = machine.main("--json")
        equal(
            (code, err),
            (
                0,
                (
                    f"WARNING: the recorded uv at '{moved}' is gone. "
                    f"'{machine.programs['uv']}' from PATH is used and "
                    "recorded instead.\n"
                ),
            ),
        )
        equal(
            runtime.installed_tools(record)["uv"], Path(machine.programs["uv"])
        )  # rewritten

    def test_an_npm_shim_that_python_refuses_is_started_through_node(
        self,
    ) -> None:
        """Retry a refused npm shim through Node.js."""
        machine = self.machine("npm")
        machine.checkout()
        machine.installed.discard("mathjax")
        npm = machine.root / "bin" / "npm.cmd"
        script = npm.parent / "node_modules" / "npm" / "bin" / "npm-cli.js"
        script.parent.mkdir(parents=True)
        script.touch()
        machine.programs["npm"] = str(npm)
        machine.refused.add(str(npm))
        mathjax = machine.root / "model/tools/mathjax"
        code, out, err = machine.main("--json")
        equal((code, err), (0, ""))
        # The shim is tried as found first; only a program Python cannot
        # start goes through node.
        equal(
            self.ran(machine, "ci"),
            [
                [str(npm), "--prefix", str(mathjax), "ci"],
                [
                    machine.programs["node"],
                    str(script),
                    "--prefix",
                    str(mathjax),
                    "ci",
                ],
            ],
        )
        machine = self.machine("npm2")
        machine.checkout()
        machine.installed.discard("mathjax")
        npm = (
            machine.root / "bin" / "npm"
        )  # refused, and no npm-cli.js beside it
        machine.programs["npm"] = str(npm)
        machine.refused.add(str(npm))
        code, out, err = machine.main("--json")
        equal((code, out), (1, ""))
        equal(
            err,
            (
                "ERROR: Could not install MathJax (batch files are not "
                "started with arguments).\n"
            ),
        )


if __name__ == "__main__":
    unittest.main()
