"""Unit tests for the cross-platform installer: no network, nothing outside a temporary folder."""

import io
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

if os.name == "nt":
    import _winapi

import install
import runtime

MCP_VENV = "tools/scrawler/mcp/.venv"
FETCH_WEIGHTS = os.fspath(install.FETCH_WEIGHTS_SCRIPT)  # the command word that fetches the weights
INSTALLING = {"clone", "venv", "pip", FETCH_WEIGHTS, "ci"}  # command words that install something
STEPS = INSTALLING | {"checkout"}
TWO_WEIGHTS = "ckpt/a.pt\nckpt/b.pt\n"
DOWNLOADING = (f"Downloading noncommercial Scrawler-open weights at revision {install.WEIGHTS_REVISION}. "
               f"Terms: {install.WEIGHTS_URL}")
UNRECORDED = ("Scrawler-open weights: revision not recorded. Run install.py to fetch revision "
              f"{install.WEIGHTS_REVISION}.")
PYMUPDF = runtime.EXPORT[runtime.EXPORT.index("--with") + 1]  # the first pinned package of the export command


def make_link(target, link):
    """A folder link: a symlink, or a junction where Windows does not allow symlinks."""
    try:
        os.symlink(target, link, target_is_directory=True)
    except OSError:
        if os.name != "nt":
            raise
        _winapi.CreateJunction(str(target), str(link))


class Machine:
    """A fake computer for install.py: it answers the probes and records every command it would start."""

    def __init__(self, root):
        self.root = root
        self.commands, self.options = [], []
        self.programs = {name: str(root / "bin" / name) for name in install.PROGRAMS}
        self.installed = set()  # interpreters that have their dependencies, and "mathjax"
        self.missing = ""  # what the weight check prints
        self.arrives = True  # whether a download brings the weights
        self.commit, self.cuda_build = install.MODEL_COMMIT, None
        self.failing, self.refused = set(), set()  # command words that exit 1, program paths that cannot start

    def create(self, path):
        path.parent.mkdir(parents=True, exist_ok=True)
        path.touch()

    def checkout(self, *, model=True, environments=("model/.venv", MCP_VENV)):
        self.create(self.root / "tools/scrawler/mcp_server.py")
        if model:
            self.create(self.root / "model/.git")
        for folder in environments:
            python = runtime.environment_python(self.root / folder)
            self.create(python)
            self.installed.add(str(python))
        self.installed.add("mathjax")

    def run(self, command, **options):
        command = [os.fspath(part) for part in command]
        self.commands.append(command)
        self.options.append(options)
        if command[0] in self.refused:
            raise ValueError("batch files are not started with arguments")
        if self.failing & set(command):
            return subprocess.CompletedProcess(command, 1, "", "")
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
        elif FETCH_WEIGHTS in command and self.arrives:
            self.missing = ""
        elif os.fspath(install.CHECK_WEIGHTS_SCRIPT) in command:
            stdout = self.missing
        elif "-c" in command:
            stdout, code = self.probe(command[command.index("-c") + 1], command[0])
        elif "-e" in command:
            code = 0 if "mathjax" in self.installed else 1
        return subprocess.CompletedProcess(command, code, stdout, "")

    def probe(self, code, program):
        if code == install.TORCH_BUILD:
            build = dict(torch_version="2.9.1+cpu", cuda_available=False, cuda_build=self.cuda_build, mps_available=True)
            return json.dumps(build) + "\n", 0 if program in self.installed else 1
        if code in (install.MODEL_MODULES, install.CHECK_MCP):
            return "", 0 if program in self.installed else 1
        return "", 0  # the environment check and the export check

    def provide(self, name):
        """The program exists as a file that starts, so that a later run finds it where the record says."""
        program = Path(self.programs[name])
        self.create(program)
        program.chmod(0o755)

    def main(self, *options):
        """-> (exit code, stdout, stderr) of install.py run on this machine."""
        out, err = io.StringIO(), io.StringIO()
        record = self.root / ".scrawler-install.json"
        with (patch.object(runtime, "ROOT", self.root), patch.object(runtime, "INSTALL_RECORD", record),
              patch.object(install, "run", self.run), patch.object(shutil, "which", self.programs.get),
              patch.object(sys, "stdout", out), patch.object(sys, "stderr", err)):
            code = install.main(list(options))
        return code, out.getvalue(), err.getvalue()


class TemporaryFolder(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name).resolve()


class ArgumentsTest(TemporaryFolder):
    def test_defaults_and_flags(self):
        args = install.parse_arguments([])
        self.assertEqual((args.torch_backend, args.check_only, args.json), ("auto", False, False))
        args = install.parse_arguments(["--torch-backend", "cpu", "--check-only", "--json"])
        self.assertEqual((args.torch_backend, args.check_only, args.json), ("cpu", True, True))

    def test_other_backends_and_unknown_options_are_rejected(self):
        for argv in (["--torch-backend", "cuda"], ["--backend", "cpu"], ["--check-only=x"]):
            with self.subTest(argv=argv):
                err = io.StringIO()
                with patch.object(sys, "stderr", err), self.assertRaises(SystemExit) as stopped:
                    install.parse_arguments(argv)
                self.assertEqual(stopped.exception.code, 2)
                self.assertIn("usage: install.py [-h] [--torch-backend {auto,cpu}] [--check-only] [--json]", err.getvalue())
                self.assertIn("install.py: error:", err.getvalue())


class RecordTest(TemporaryFolder):
    def test_record_round_trip_and_tool_path_prefer_a_recorded_file_then_path(self):
        record = self.root / ".scrawler-install.json"
        self.assertEqual(runtime.installed_tools(record), {})
        suffix = ".exe" if os.name == "nt" else ""
        uv, node = (self.root / "tools" / (name + suffix) for name in ("uv", "node"))
        for program in (uv, node):
            program.parent.mkdir(exist_ok=True)
            program.touch()
            program.chmod(0o755)
        install.write_record(record, install.MODEL_COMMIT, install.WEIGHTS_REVISION, {"uv": uv, "node": node})
        tools = {"uv": str(uv), "node": str(node)}
        self.assertEqual(json.loads(record.read_text(encoding="utf-8")),
                         {"model_commit": install.MODEL_COMMIT, "weights_revision": install.WEIGHTS_REVISION,
                          "tools": tools})
        self.assertIn('\n  "model_commit"', record.read_text(encoding="utf-8"))  # json.dumps(..., indent=2)
        self.assertEqual(runtime.installed_tools(record), {"uv": uv, "node": node})
        self.assertEqual(runtime.tool_path("uv", record), str(uv))  # the recorded file before PATH
        self.assertEqual(runtime.tool_path("node", record), str(node))
        self.assertEqual(runtime.tool_path("npm", record), shutil.which("npm"))  # never recorded
        uv.unlink()
        self.assertEqual(runtime.tool_path("uv", record), shutil.which("uv"))  # gone: PATH again
        record.write_text("{not json", encoding="utf-8")
        self.assertEqual((runtime.installed_tools(record), runtime.tool_path("uv", record)),
                         ({}, shutil.which("uv")))  # a damaged record is no record
        self.assertEqual((runtime.read_record(record), install.recorded_weights_revision(record)), ({}, None))

    def test_the_weights_revision_is_read_from_the_record_only_where_one_was_written(self):
        record = self.root / ".scrawler-install.json"
        self.assertEqual(install.recorded_weights_revision(record), None)  # no record at all
        # A record of an earlier install.py, which did not pin the weights: its tools still count.
        tools = {"uv": str(self.root / "uv"), "node": str(self.root / "node")}
        record.write_text(json.dumps({"model_commit": install.MODEL_COMMIT, "tools": tools}), encoding="utf-8")
        self.assertEqual((runtime.read_record(record), install.recorded_weights_revision(record)),
                         ({"model_commit": install.MODEL_COMMIT, "tools": tools}, None))
        self.assertEqual(runtime.installed_tools(record), {name: Path(path) for name, path in tools.items()})
        install.write_record(record, install.MODEL_COMMIT, "0" * 40, {})
        self.assertEqual(install.recorded_weights_revision(record), "0" * 40)
        record.write_text(json.dumps(["not", "a", "document"]), encoding="utf-8")
        self.assertEqual((runtime.read_record(record), install.recorded_weights_revision(record)), ({}, None))

    def test_programs_come_from_the_record_then_from_path_as_absolute_paths(self):
        record = self.root / ".scrawler-install.json"
        on_path = {name: str(self.root / "bin" / name) for name in install.PROGRAMS}
        with patch.object(shutil, "which", on_path.get):
            programs, gone = install.find_programs(record)
            self.assertEqual(programs, {name: Path(on_path[name]) for name in install.PROGRAMS})
            self.assertEqual(gone, [])
            uv, node = (self.root / "recorded" / name for name in ("uv", "node"))
            for program in (uv, node):
                program.parent.mkdir(exist_ok=True)
                program.touch()
                program.chmod(0o755)
            install.write_record(record, install.MODEL_COMMIT, install.WEIGHTS_REVISION, {"uv": uv, "node": node})
            programs, gone = install.find_programs(record)
            self.assertEqual((programs["uv"], programs["node"], gone), (uv, node, []))
            uv.unlink()
            programs, gone = install.find_programs(record)
            self.assertEqual((programs["uv"], gone), (Path(on_path["uv"]), [("uv", uv)]))
            on_path["git"] = "git"  # a relative PATH entry becomes an absolute location
            self.assertEqual(install.find_programs(record)[0]["git"], Path.cwd() / "git")
            del on_path["git"]
            with self.assertRaisesRegex(install.InstallError,
                                        "^Required command 'git' was not found in PATH\\. "
                                        "See INSTALL.md, then open a new terminal window\\.$"):
                install.find_programs(record)


class StagingTest(TemporaryFolder):
    def setUp(self):
        super().setUp()
        self.project = self.root / "project"
        self.project.mkdir()

    def fill(self, folder):
        """A folder with a read-only file, as a git clone leaves its object files."""
        (folder / "objects").mkdir(parents=True)
        (folder / "objects" / "pack").write_bytes(b"pack")
        (folder / "objects" / "pack").chmod(0o444)
        return folder

    def test_only_a_real_folder_directly_inside_the_project_is_removed(self):
        inside = self.fill(self.project / (".scrawler-model-" + "a" * 32))
        self.assertTrue(install.remove_staging(inside, self.project))
        self.assertFalse(inside.exists())
        kept = (self.fill(self.root / "elsewhere" / (".scrawler-model-" + "b" * 32)),
                self.fill(self.project / "nested" / (".scrawler-model-" + "c" * 32)))
        for folder in kept:
            self.assertFalse(install.remove_staging(folder, self.project))
            self.assertTrue(folder.exists())
        a_file = self.project / (".scrawler-model-" + "d" * 32)  # a file is not a clone in progress
        a_file.touch()
        self.assertFalse(install.remove_staging(a_file, self.project))
        self.assertTrue(a_file.is_file())
        self.assertFalse(install.remove_staging(self.project / (".scrawler-model-" + "e" * 32), self.project))

    def test_a_link_to_another_folder_is_never_followed(self):
        payload = self.root / "elsewhere"
        (payload / "keep").mkdir(parents=True)
        staging = self.project / (".scrawler-model-" + "f" * 32)
        make_link(payload, staging)
        self.assertFalse(install.remove_staging(staging, self.project))
        self.assertTrue((payload / "keep").is_dir())
        self.assertTrue(staging.exists())


class ParsingTest(TemporaryFolder):
    def test_missing_weights_are_the_nonempty_lines_of_the_check(self):
        self.assertEqual(install.parse_missing_weights("a.pt\n\n b.pt \r\n\n"), ["a.pt", "b.pt"])
        self.assertEqual(install.parse_missing_weights(""), [])

    def test_weight_check_lists_missing_and_empty_files_of_a_fake_downloader(self):
        model = self.root / "модель"
        model.mkdir()
        downloader = model / "download_weights.py"
        downloader.write_text(
            'WRITER = ["a.pt", "b.pt"]\n'
            'SITE = ["sub/c.pt"]\n'
            'TRACER = ["optional.pt"]\n'
            'if __name__ == "__main__":\n'
            '    raise RuntimeError("The check must not run the download")\n',
            encoding="utf-8",
        )
        (model / "a.pt").write_bytes(b"weights")
        empty_weight, missing_weight = model / "b.pt", model / "sub" / "c.pt"
        empty_weight.touch()
        self.assertEqual(install.missing_weights(sys.executable, downloader, "Failed"),
                         [str(empty_weight), str(missing_weight)])
        empty_weight.write_bytes(b"weights")
        missing_weight.parent.mkdir()
        missing_weight.write_bytes(b"weights")
        self.assertEqual(install.missing_weights(sys.executable, downloader, "Failed"), [])

    def test_weights_fetch_asks_the_hub_for_the_revision_and_the_writer_and_site_files_of_a_fake_downloader(self):
        model = self.root / "модель"
        model.mkdir()
        downloader = model / "download_weights.py"
        downloader.write_text(
            'REPO = "someone/weights"\n'
            'WRITER = ["a.pt", "b.pt"]\n'
            'SITE = ["sub/c.pt"]\n'
            'TRACER = ["optional.pt"]\n'
            'BILINGUAL = ["english.pt"]\n'
            'if __name__ == "__main__":\n'
            '    raise RuntimeError("The fetch must not run the download of the downloader")\n',
            encoding="utf-8",
        )
        hub, log = self.root / "hub", self.root / "snapshot.json"
        hub.mkdir()
        (hub / "huggingface_hub.py").write_text(
            'import json, os\n'
            'def snapshot_download(repo, **options):\n'
            '    with open(os.environ["FAKE_SNAPSHOT"], "w", encoding="utf-8") as log:\n'
            '        json.dump([repo, options], log)\n',
            encoding="utf-8",
        )
        python = Path(sys.executable)
        self.assertEqual(install.weights_download(python, downloader),
                         [python, "-I", "-B", "-X", "utf8", install.FETCH_WEIGHTS_SCRIPT, downloader,
                          install.WEIGHTS_REVISION])
        # The fake Hub stands in through PYTHONPATH, which -I ignores: the same script, started without the flag.
        revision = "b" * 40
        command = [python, "-B", "-X", "utf8", install.FETCH_WEIGHTS_SCRIPT, downloader, revision]
        with (self.root / "stderr.log").open("w", encoding="utf-8") as handle, patch.object(sys, "stderr", handle):
            install.step(command, "Failed", env={**os.environ, "PYTHONPATH": str(hub), "FAKE_SNAPSHOT": str(log)})
        self.assertEqual((self.root / "stderr.log").read_text(encoding="utf-8"),
                         f"weights of revision {revision} are in {model}\n")
        self.assertEqual(json.loads(log.read_text(encoding="utf-8")),
                         ["someone/weights", {"revision": revision, "allow_patterns": ["a.pt", "b.pt", "sub/c.pt"],
                                              "local_dir": str(model)}])

    def test_torch_build_comes_from_the_last_line_of_the_probe(self):
        build = dict(torch_version="2.9.1", cuda_available=True, cuda_build="12.8", mps_available=False)
        text = "warning\n" + json.dumps(dict(build, extra=1)) + "\n"
        with patch.object(install, "run", return_value=subprocess.CompletedProcess([], 0, text, "")) as run:
            self.assertEqual(install.torch_build("python"), build)
        self.assertEqual(run.call_args.args[0], ["python", "-I", "-B", "-c", install.TORCH_BUILD])
        for stdout in ("", "[]", "{}"):
            with self.subTest(stdout=stdout), \
                    patch.object(install, "run", return_value=subprocess.CompletedProcess([], 0, stdout, "")):
                with self.assertRaisesRegex(install.InstallError, "^Could not read the PyTorch build information"):
                    install.torch_build("python")
        with patch.object(install, "run", return_value=subprocess.CompletedProcess([], 1, "", "")):
            with self.assertRaisesRegex(install.InstallError,
                                        "^Could not load Scrawler-open Python dependencies\\. "
                                        "See INSTALL.md \\(exit 1\\)\\.$"):
                install.torch_build("python")

    def test_weights_download_turns_xet_off_only_when_the_user_left_it_alone(self):
        self.assertEqual(install.download_environment({"A": "1"}), {"A": "1", "HF_HUB_DISABLE_XET": "1"})
        self.assertIsNone(install.download_environment({"HF_HUB_DISABLE_XET": "0"}))

    def test_windows_npm_shim_can_be_started_through_node(self):
        node = self.root / "node"
        npm = self.root / "npm" / "npm.cmd"
        script = npm.parent / "node_modules" / "npm" / "bin" / "npm-cli.js"
        call = [str(npm), "--prefix", "mathjax", "ci"]
        self.assertIsNone(install.batch_fallback(call, node))  # npm-cli.js is not there
        script.parent.mkdir(parents=True)
        script.touch()
        self.assertEqual(install.batch_fallback(call, node), [str(node), str(script), "--prefix", "mathjax", "ci"])
        self.assertIsNone(install.batch_fallback([str(npm.with_name("npm")), "ci"], node))  # not a batch file

    def test_probes_are_valid_python_and_cover_the_ps1_checks(self):
        for snippet in (install.CHECK_VENV, install.MODEL_MODULES, install.TORCH_BUILD,
                        install.CHECK_MCP, install.CHECK_EXPORT):
            compile(snippet, "<probe>", "exec")
        self.assertTrue(install.TORCH_BUILD.startswith(install.MODEL_MODULES))
        self.assertIn("cuda_build=torch.version.cuda, mps_available=torch.backends.mps.is_available()",
                      install.TORCH_BUILD)
        self.assertEqual(install.CHECK_VENV,
                         "import os, sys; sys.exit(0 if sys.version_info[:2] == (3, 12) "
                         "and sys.prefix != sys.base_prefix and os.path.samefile(sys.prefix, sys.argv[1]) else 1)")

    def test_result_has_the_documented_shape_and_ascii_json(self):
        build = dict(torch_version="2.9.1+cu128", cuda_available=True, cuda_build="12.8", mps_available=False)
        folder = self.root / "инструменты"
        uv, node, python, server = (folder / name for name in ("uv", "node", "python", "mcp_server.py"))
        result = install.result_document(build, {"uv": uv, "node": node}, python, server, install.WEIGHTS_REVISION)
        self.assertEqual(list(result), ["status", "model_commit", "weights_revision", "weights_terms", "torch_version",
                                        "cuda_available", "cuda_build", "mps_available", "tools", "mcp"])
        self.assertEqual(result["mcp"], {"command": str(python), "args": [str(server)],
                                         "working_directory": str(runtime.ROOT)})
        self.assertEqual((result["status"], result["weights_revision"], result["weights_terms"]),
                         ("ready", install.WEIGHTS_REVISION, install.WEIGHTS_URL))
        self.assertEqual({key: result[key] for key in build}, build)
        text = json.dumps(result, indent=2)
        text.encode("ascii")
        self.assertEqual(json.loads(text)["tools"], {"uv": str(uv), "node": str(node)})
        lines = install.summary(result).splitlines()
        self.assertEqual(len(lines), 5)
        self.assertEqual(lines[0], "Scrawler is ready. PyTorch 2.9.1+cu128, CUDA available True, MPS available False.")
        self.assertEqual(lines[1], f"Scrawler-open weight terms: {install.WEIGHTS_URL}")
        self.assertEqual(lines[2], f"Scrawler-open weights: revision {install.WEIGHTS_REVISION}.")
        self.assertEqual(lines[4], f'"{python}" "{server}"')
        result = install.result_document(build, {"uv": uv, "node": node}, python, server, None)  # a check, no record
        self.assertEqual(json.loads(json.dumps(result))["weights_revision"], None)
        self.assertEqual(install.summary(result).splitlines()[2], UNRECORDED)


class PinningTest(unittest.TestCase):
    """What a result depends on outside this repository: the export dependencies, the weights and the CI actions."""

    def test_export_dependencies_are_pinned_to_the_versions_the_export_was_checked_with(self):
        requirements = [runtime.EXPORT[index + 1] for index, word in enumerate(runtime.EXPORT) if word == "--with"]
        self.assertEqual(requirements, ["pymupdf==2.3", "pillow==13.0.0"])

    def test_weights_revision_is_a_commit_hash_of_the_hub(self):
        self.assertRegex(install.WEIGHTS_REVISION, r"^[0-9a-f]{40}$")

    def test_ci_actions_are_pinned_to_the_commit_of_their_version(self):
        workflow = (runtime.ROOT / ".github/workflows/ci.yml").read_text(encoding="utf-8")
        uses = re.findall(r"^ +- uses: (\S+)@(\S+) +# (v[\d.]+)$", workflow, re.M)
        self.assertEqual(len(uses), len(re.findall(r"^ +- uses: ", workflow, re.M)))
        for action, commit, version in uses:
            self.assertRegex(commit, r"^[0-9a-f]{40}$", action)


class ProcessTest(TemporaryFolder):
    def test_probes_report_the_exit_code_the_output_and_a_missing_program(self):
        self.assertEqual(install.output([sys.executable, "-c", "print('ok')"], "Failed"), "ok\n")
        self.assertTrue(install.succeeded([sys.executable, "-c", "pass"]))
        self.assertFalse(install.succeeded([sys.executable, "-c", "raise SystemExit(3)"]))
        with self.assertRaisesRegex(install.InstallError, "^Failed \\(exit 3\\)\\.$"):
            install.output([sys.executable, "-c", "raise SystemExit(3)"], "Failed")
        with self.assertRaisesRegex(install.InstallError, "^Failed \\(exit 2\\)\\.$"):
            install.step([sys.executable, "-c", "raise SystemExit(2)"], "Failed")
        missing = str(self.root / "no-such-program")
        self.assertFalse(install.succeeded([missing]))
        with self.assertRaises(install.NotStarted) as stopped:
            install.step([missing], "Failed")
        self.assertIsInstance(stopped.exception, install.InstallError)
        self.assertRegex(str(stopped.exception), r"^Failed \(.+\)\.$")

    def test_installation_step_output_goes_to_stderr(self):
        with (self.root / "stderr.log").open("w", encoding="utf-8") as handle:
            with patch.object(sys, "stderr", handle):
                install.step([sys.executable, "-c", "print('progress')"], "Failed")
        self.assertEqual((self.root / "stderr.log").read_text(encoding="utf-8"), "progress\n")

    def test_environment_check_accepts_only_the_interpreters_own_3_12_venv(self):
        command = [sys.executable, "-I", "-B", "-c", install.CHECK_VENV]
        self.assertEqual(install.succeeded([*command, sys.prefix]), sys.prefix != sys.base_prefix)
        self.assertFalse(install.succeeded([*command, self.root]))

    def test_errors_are_one_line_on_stderr_with_exit_code_1_and_nothing_on_stdout(self):
        out, err = io.StringIO(), io.StringIO()
        server = self.root / "tools/scrawler/mcp_server.py"
        with (patch.object(runtime, "ROOT", self.root),
              patch.object(runtime, "INSTALL_RECORD", self.root / ".scrawler-install.json"),
              patch.object(sys, "stdout", out), patch.object(sys, "stderr", err)):
            self.assertEqual(install.main(["--json"]), 1)
            self.assertEqual(install.main([]), 1)
            with patch.object(install, "install", side_effect=KeyboardInterrupt):
                self.assertEqual(install.main([]), 130)
        self.assertEqual(out.getvalue(), "")
        self.assertEqual(err.getvalue().splitlines(), 2 * [f"ERROR: MCP server is missing at '{server}'. "
                         "Use a complete checkout of the Scrawler pipeline."])
        self.assertFalse((self.root / ".scrawler-install.json").exists())


class SimulatedInstallationTest(TemporaryFolder):
    def machine(self, name, **state):
        machine = Machine(self.root / name)
        machine.root.mkdir()
        for attribute, value in state.items():
            setattr(machine, attribute, value)
        return machine

    def ran(self, machine, *words):
        """The recorded commands that contain all the words."""
        return [command for command in machine.commands if all(word in command for word in words)]

    def test_check_only_verifies_a_complete_installation_and_changes_nothing(self):
        machine = self.machine("check")
        machine.checkout()
        before = sorted(str(path) for path in machine.root.rglob("*"))
        code, out, err = machine.main("--check-only", "--json")
        self.assertEqual((code, err), (0, ""))
        python = runtime.environment_python(machine.root / MCP_VENV)
        model_python = runtime.environment_python(machine.root / "model/.venv")
        server = str(machine.root / "tools/scrawler/mcp_server.py")
        self.assertEqual(json.loads(out), {
            "status": "ready", "model_commit": install.MODEL_COMMIT, "weights_revision": None,
            "weights_terms": install.WEIGHTS_URL, "torch_version": "2.9.1+cpu", "cuda_available": False,
            "cuda_build": None, "mps_available": True,
            "tools": {"uv": machine.programs["uv"], "node": machine.programs["node"]},
            "mcp": {"command": str(python), "args": [server], "working_directory": str(machine.root)}})
        probed = [command[0] for command in machine.commands]
        self.assertEqual((probed[0], probed[-2]), (machine.programs["git"], machine.programs["node"]))
        self.assertEqual((probed.count(str(model_python)), probed.count(str(python))), (3, 2))
        self.assertFalse(any(INSTALLING & set(command) for command in machine.commands))
        self.assertFalse((machine.root / ".scrawler-install.json").exists())
        self.assertEqual(sorted(str(path) for path in machine.root.rglob("*")), before)
        code, out, err = machine.main("--check-only")
        self.assertEqual((code, err), (0, ""))
        self.assertEqual(out.splitlines()[0], "Scrawler is ready. PyTorch 2.9.1+cpu, CUDA available False, "
                                              "MPS available True.")
        self.assertEqual(out.splitlines()[2], UNRECORDED)  # no run has recorded a revision of these weights yet
        self.assertEqual(out.splitlines()[-1], f'"{python}" "{server}"')

    def test_a_check_reports_the_recorded_weights_revision_and_refuses_another_one_without_fetching(self):
        machine = self.machine("revision")
        machine.checkout()
        for name in ("uv", "node"):
            machine.provide(name)
        record, old = machine.root / ".scrawler-install.json", "0" * 40
        tools = {name: machine.programs[name] for name in ("uv", "node")}
        # A record of an earlier install.py names weights but no revision; a check passes and fetches nothing.
        earlier = json.dumps({"model_commit": install.MODEL_COMMIT, "tools": tools})
        install.write_record(record, install.MODEL_COMMIT, install.WEIGHTS_REVISION, tools)
        pinned = record.read_text(encoding="utf-8")
        install.write_record(record, install.MODEL_COMMIT, old, tools)
        another = record.read_text(encoding="utf-8")
        for text, revision in ((earlier, None), (pinned, install.WEIGHTS_REVISION)):
            record.write_text(text, encoding="utf-8")
            code, out, err = machine.main("--check-only", "--json")
            self.assertEqual((code, err), (0, ""))
            self.assertEqual(json.loads(out)["weights_revision"], revision)
            self.assertEqual(record.read_text(encoding="utf-8"), text)  # a check never writes the record
        record.write_text(another, encoding="utf-8")
        code, out, err = machine.main("--check-only", "--json")
        self.assertEqual((code, out), (1, ""))
        self.assertEqual(err, f"ERROR: Scrawler-open weights are recorded at revision {old}. "
                              f"Expected {install.WEIGHTS_REVISION}. Run install.py to download them.\n")
        self.assertEqual(record.read_text(encoding="utf-8"), another)
        self.assertFalse(any(FETCH_WEIGHTS in command for command in machine.commands))
        # A complete installation of another revision is brought to the pinned one, then recorded.
        code, out, err = machine.main("--json")
        self.assertEqual((code, err), (0, DOWNLOADING + "\n"))
        model_python = runtime.environment_python(machine.root / "model/.venv")
        self.assertEqual(self.ran(machine, FETCH_WEIGHTS),
                         [[str(model_python), "-I", "-B", "-X", "utf8", FETCH_WEIGHTS,
                           str(machine.root / "model/download_weights.py"), install.WEIGHTS_REVISION]])
        self.assertEqual(json.loads(record.read_text(encoding="utf-8")),
                         {"model_commit": install.MODEL_COMMIT, "weights_revision": install.WEIGHTS_REVISION,
                          "tools": tools})
        self.assertEqual(json.loads(out)["weights_revision"], install.WEIGHTS_REVISION)

    def test_a_second_run_keeps_what_works_and_refreshes_only_the_mcp_side_and_the_record(self):
        machine = self.machine("again")
        machine.checkout()
        for name in ("uv", "node"):
            machine.provide(name)
        code, out, err = machine.main("--json")
        self.assertEqual((code, err), (0, DOWNLOADING + "\n"))  # weights without a recorded revision are aligned once
        self.assertEqual(len(self.ran(machine, FETCH_WEIGHTS)), 1)
        self.assertEqual(json.loads(out)["weights_revision"], install.WEIGHTS_REVISION)
        count = len(machine.commands)
        code, out, err = machine.main("--json")
        self.assertEqual((code, err), (0, ""))
        self.assertFalse(any((INSTALLING - {"pip"}) & set(command) for command in machine.commands[count:]))
        machine.commands = machine.commands[count:]  # the second run only
        uv = machine.programs["uv"]
        python, server = runtime.environment_python(machine.root / MCP_VENV), machine.root / "tools/scrawler/mcp_server.py"
        self.assertEqual(self.ran(machine, "pip", "install"),
                         [[uv, "pip", "install", "--python", str(python), "--requirements", str(server)]])
        self.assertEqual(self.ran(machine, "python", "-c"), [[uv, *runtime.EXPORT, "python", "-c", install.CHECK_EXPORT]])
        record = machine.root / ".scrawler-install.json"
        tools = {"uv": machine.programs["uv"], "node": machine.programs["node"]}
        self.assertEqual(json.loads(record.read_text(encoding="utf-8")),
                         {"model_commit": install.MODEL_COMMIT, "weights_revision": install.WEIGHTS_REVISION,
                          "tools": tools})
        self.assertEqual(runtime.installed_tools(record), {name: Path(path) for name, path in tools.items()})
        self.assertEqual(json.loads(out)["tools"], tools)

    def test_a_fresh_machine_gets_every_step_of_install_ps1_in_order(self):
        machine = self.machine("fresh", missing=TWO_WEIGHTS)
        machine.create(machine.root / "tools/scrawler/mcp_server.py")
        code, out, err = machine.main("--json", "--torch-backend", "cpu")
        self.assertEqual((code, err), (0, DOWNLOADING + "\n"))
        self.assertEqual([next(iter(STEPS & set(command))) for command in machine.commands if STEPS & set(command)],
                         ["clone", "checkout", "venv", "venv", "pip", FETCH_WEIGHTS, "ci", "pip"])
        root, programs = machine.root, machine.programs
        model_venv, mcp_venv = root / "model/.venv", root / MCP_VENV
        model_python, mcp_python = runtime.environment_python(model_venv), runtime.environment_python(mcp_venv)
        mathjax, server = root / "model/tools/mathjax", root / "tools/scrawler/mcp_server.py"
        clone, checkout = self.ran(machine, "clone")[0], self.ran(machine, "checkout")[0]
        staging = Path(clone[-1])
        self.assertEqual(staging.parent, root)
        self.assertRegex(staging.name, r"^\.scrawler-model-[0-9a-f]{32}$")
        self.assertEqual(clone, [programs["git"], "clone", "--no-checkout", install.MODEL_URL, str(staging)])
        self.assertEqual(checkout, [programs["git"], "-C", str(staging), "checkout", "--detach", install.MODEL_COMMIT])
        self.assertTrue((root / "model/.git").is_file())  # the staging folder became model/
        self.assertEqual([path.name for path in root.iterdir() if path.name.startswith(".scrawler-model-")], [])
        self.assertEqual(self.ran(machine, "venv"), [[programs["uv"], "venv", "--python", "3.12", "--managed-python", str(venv)]
                                                    for venv in (model_venv, mcp_venv)])
        self.assertEqual(self.ran(machine, "--torch-backend"),
                         [[programs["uv"], "pip", "install", "--python", str(model_python), "--torch-backend", "cpu",
                           "-r", str(root / "model/requirements.txt")]])
        download, = self.ran(machine, FETCH_WEIGHTS)
        self.assertEqual(download, [str(model_python), "-I", "-B", "-X", "utf8", FETCH_WEIGHTS,
                                    str(root / "model/download_weights.py"), install.WEIGHTS_REVISION])
        environments = [options.get("env") for options in machine.options]
        self.assertEqual([env is not None for env in environments],
                         [command == download for command in machine.commands])
        self.assertEqual(environments[machine.commands.index(download)], {**os.environ, install.XET: "1"})
        weight_script = str(install.CHECK_WEIGHTS_SCRIPT)
        checks = self.ran(machine, weight_script)
        self.assertEqual(checks, 2 * [[str(model_python), "-I", "-B", "-X", "utf8", weight_script,
                                      str(root / "model/download_weights.py")]])
        self.assertEqual(self.ran(machine, "--prefix"), [[programs["npm"], "--prefix", str(mathjax), "ci"]])
        self.assertEqual(self.ran(machine, "--requirements"),
                         [[programs["uv"], "pip", "install", "--python", str(mcp_python), "--requirements", str(server)]])
        mathjax_file = str(mathjax / "node_modules/mathjax-full/js/mathjax.js")
        checks = self.ran(machine, "-e")
        self.assertEqual(checks, 2 * [[programs["node"], "-e", install.CHECK_MATHJAX, mathjax_file]])
        tools = {"uv": programs["uv"], "node": programs["node"]}
        self.assertEqual(json.loads(out)["tools"], tools)
        self.assertEqual(json.loads(out)["weights_revision"], install.WEIGHTS_REVISION)
        self.assertEqual(json.loads((root / ".scrawler-install.json").read_text(encoding="utf-8")),
                         {"model_commit": install.MODEL_COMMIT, "weights_revision": install.WEIGHTS_REVISION,
                          "tools": tools})
        self.assertEqual(runtime.installed_tools(root / ".scrawler-install.json"),
                         {name: Path(path) for name, path in tools.items()})

    def test_a_users_xet_setting_is_left_to_the_download(self):
        machine = self.machine("xet", missing="ckpt/a.pt\n")
        machine.create(machine.root / "tools/scrawler/mcp_server.py")
        with patch.dict(os.environ, {install.XET: "0"}):
            code, out, err = machine.main("--json")
        self.assertEqual(code, 0, err)
        download, = self.ran(machine, FETCH_WEIGHTS)
        self.assertIsNone(machine.options[machine.commands.index(download)].get("env"))

    def test_expected_failures_are_one_line_on_stderr_with_exit_code_1(self):
        def server(machine):
            machine.create(machine.root / "tools/scrawler/mcp_server.py")

        def complete(machine, without=()):
            """A complete installation, less the interpreters or MathJax named in without."""
            machine.checkout()
            for item in without:
                machine.installed.discard("mathjax" if item == "mathjax"
                                          else str(runtime.environment_python(machine.root / item)))

        model, model_venv, mcp_venv = "model", "model/.venv", MCP_VENV
        cpu = lambda m: (f"The existing model environment uses a CUDA build of PyTorch. For a CPU-only build, "
                         f"move '{m.root / model_venv}' aside and rerun with --torch-backend cpu.")
        rows = [  # name, options, fake state, fixture, failing command words, the error line
            ("wrong commit", ("--check-only", "--json"), {"commit": "0" * 40}, complete, (),
             lambda m: f"Scrawler-open at '{m.root / model}' is at {'0' * 40}. Expected {install.MODEL_COMMIT}. "
                       "Move the existing checkout aside or select the expected commit yourself."),
            ("weights missing in a check", ("--check-only", "--json"), {"missing": TWO_WEIGHTS}, complete, (),
             lambda m: "Required weight files are missing or empty: ckpt/a.pt, ckpt/b.pt. "
                       "Run install.py to download them."),
            ("CUDA build in a CPU check", ("--check-only", "--torch-backend", "cpu", "--json"),
             {"cuda_build": "12.8"}, complete, (), cpu),
            ("no model in a check", ("--check-only", "--json"), {}, server, (),
             lambda m: f"Scrawler-open is missing at '{m.root / model}'. Run install.py."),
            ("a folder that is no checkout", ("--json",), {},
             lambda m: (server(m), (m.root / model).mkdir()), (),
             lambda m: f"Expected a Scrawler-open checkout at '{m.root / model}'. "
                       "Move the existing path aside before installing."),
            ("no MCP environment in a check", ("--check-only", "--json"), {},
             lambda m: m.checkout(environments=(model_venv,)), (),
             lambda m: f"Python environment is missing at '{m.root / mcp_venv}'. Run install.py."),
            ("a folder that is no environment", ("--json",), {},
             lambda m: (m.checkout(environments=()), (m.root / model_venv).mkdir()), (),
             lambda m: f"The existing path '{m.root / model_venv}' is not a usable Python 3.12 virtual "
                       "environment. Move it aside and rerun install.py."),
            ("PyTorch does not import in a check", ("--check-only", "--json"), {},
             lambda m: complete(m, (model_venv,)), (),
             lambda m: "Could not load Scrawler-open Python dependencies. See INSTALL.md (exit 1)."),
            ("MathJax missing in a check", ("--check-only", "--json"), {}, lambda m: complete(m, ("mathjax",)), (),
             lambda m: "MathJax is unavailable. Run install.py to install it (exit 1)."),
            ("MCP dependencies missing in a check", ("--check-only", "--json"), {},
             lambda m: complete(m, (mcp_venv,)), (),
             lambda m: "Could not load MCP server dependencies. Run install.py to install them (exit 1)."),
            ("weights still missing after the download", ("--json",), {"missing": TWO_WEIGHTS, "arrives": False},
             complete, (),
             lambda m: "Required weight files are missing or empty: ckpt/a.pt, ckpt/b.pt. "
                       "Run install.py to download them."),
            ("download fails", ("--json",), {"missing": TWO_WEIGHTS}, complete, (FETCH_WEIGHTS,),
             lambda m: "Could not download Scrawler-open weights (exit 1)."),
            ("version unreadable", ("--check-only", "--json"), {}, complete, ("rev-parse",),
             lambda m: f"Could not read the Scrawler-open version at '{m.root / model}' (exit 1)."),
            ("clone fails", ("--json",), {}, server, ("clone",), lambda m: "Could not clone Scrawler-open (exit 1)."),
            ("checkout fails", ("--json",), {}, server, ("checkout",),
             lambda m: f"Could not check out Scrawler-open at {install.MODEL_COMMIT} (exit 1)."),
            ("environment creation fails", ("--json",), {}, server, ("venv",),
             lambda m: f"Could not create the Python 3.12 environment at '{m.root / model_venv}' (exit 1)."),
            ("model dependencies fail", ("--json",), {}, lambda m: complete(m, (model_venv,)),
             ("--torch-backend",), lambda m: "Could not install Scrawler-open Python dependencies (exit 1)."),
            ("MathJax installation fails", ("--json",), {}, lambda m: complete(m, ("mathjax",)), ("ci",),
             lambda m: "Could not install MathJax (exit 1)."),
            ("MCP dependencies fail", ("--json",), {}, complete, ("--requirements",),
             lambda m: "Could not install MCP server dependencies (exit 1)."),
            ("export probe fails", ("--json",), {}, complete, (PYMUPDF,),
             lambda m: "Could not prepare PDF export dependencies (exit 1)."),
        ]
        for index, (name, options, state, fixture, failing, expected) in enumerate(rows):
            with self.subTest(name=name):
                machine = self.machine(f"failure{index}", **state)
                machine.failing = set(failing)
                fixture(machine)
                code, out, err = machine.main(*options)
                self.assertEqual((code, out), (1, ""))
                # The line about the download is progress on stderr, not part of the error.
                self.assertEqual(err.splitlines(),
                                 [DOWNLOADING] * any(FETCH_WEIGHTS in command for command in machine.commands)
                                 + ["ERROR: " + expected(machine)])
                self.assertFalse((machine.root / ".scrawler-install.json").exists())  # written only at the very end
                self.assertEqual([path.name for path in machine.root.iterdir()
                                  if path.name.startswith(".scrawler-model-")], [])
                if name in ("clone fails", "checkout fails"):
                    self.assertEqual([path.name for path in machine.root.iterdir()], ["tools"])  # staging removed
                if name in ("download fails", "weights still missing after the download"):
                    self.assertEqual(len(self.ran(machine, FETCH_WEIGHTS)), 1)

    def test_a_cuda_build_stops_a_cpu_installation_before_anything_is_changed(self):
        machine = self.machine("cuda", cuda_build="12.8", missing=TWO_WEIGHTS)
        machine.checkout()
        code, out, err = machine.main("--torch-backend", "cpu", "--json")
        self.assertEqual((code, out), (1, ""))
        self.assertEqual(err, f"ERROR: The existing model environment uses a CUDA build of PyTorch. For a CPU-only "
                              f"build, move '{machine.root / 'model/.venv'}' aside and rerun with "
                              "--torch-backend cpu.\n")
        self.assertFalse(any(INSTALLING & set(command) for command in machine.commands))

    def test_a_gone_recorded_program_is_reported_and_replaced(self):
        machine = self.machine("gone")
        machine.checkout()
        node = Path(machine.programs["node"])  # the recorded node still starts
        machine.create(node)
        node.chmod(0o755)
        record = machine.root / ".scrawler-install.json"
        moved = machine.root / "moved" / "uv"
        install.write_record(record, install.MODEL_COMMIT, install.WEIGHTS_REVISION,
                             {"uv": moved, "node": Path(machine.programs["node"])})
        before = record.read_text(encoding="utf-8")
        code, out, err = machine.main("--check-only", "--json")
        self.assertEqual((code, err), (0, f"WARNING: the recorded uv at '{moved}' is gone. "
                                           f"Run install.py to update '{record}'.\n"))
        self.assertEqual(record.read_text(encoding="utf-8"), before)  # a check never writes the record
        self.assertEqual(json.loads(out)["tools"],
                         {"uv": machine.programs["uv"], "node": machine.programs["node"]})
        code, out, err = machine.main("--json")
        self.assertEqual((code, err), (0, f"WARNING: the recorded uv at '{moved}' is gone. "
                                           f"'{machine.programs['uv']}' from PATH is used and recorded instead.\n"))
        self.assertEqual(runtime.installed_tools(record)["uv"], Path(machine.programs["uv"]))  # rewritten

    def test_an_npm_shim_that_python_refuses_is_started_through_node(self):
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
        self.assertEqual((code, err), (0, DOWNLOADING + "\n"))  # a first run, the revision is not recorded yet
        # The shim is tried as found first; only a program Python cannot start goes through node.
        self.assertEqual(self.ran(machine, "ci"), [[str(npm), "--prefix", str(mathjax), "ci"],
                                                  [machine.programs["node"], str(script), "--prefix", str(mathjax), "ci"]])
        machine = self.machine("npm2")
        machine.checkout()
        machine.installed.discard("mathjax")
        npm = machine.root / "bin" / "npm"  # refused, and no npm-cli.js beside it
        machine.programs["npm"] = str(npm)
        machine.refused.add(str(npm))
        code, out, err = machine.main("--json")
        self.assertEqual((code, out), (1, ""))
        self.assertEqual(err, DOWNLOADING + "\nERROR: Could not install MathJax "
                                             "(batch files are not started with arguments).\n")


if __name__ == "__main__":
    unittest.main()
