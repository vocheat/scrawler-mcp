"""Unit tests of the generation entry point and of the worker's launcher monitor.

No model, uv or GPU is run: the children are recorded, or a one-line Python process stands in.
"""

import contextlib
from importlib.util import find_spec
import io
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
from tempfile import TemporaryDirectory
import threading
import time
import unittest
from unittest.mock import patch

import generate
import ink_worker
import runtime

RUN = subprocess.run  # the real launcher of children, kept while subprocess.run is replaced
PAGE = "// @page id=01 format=A4\n// @block id=B01 role=setup task=1\n1\n// @endblock\n"

# A worker that reports the code os._exit gives it, and its short-lived launcher.
ORPHAN_WORKER = r"""
import os, sys, time
sys.path.insert(0, sys.argv[1])
import ink_worker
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
worker = subprocess.Popen([sys.executable, "-X", "utf8", "-B", "-c", *sys.argv[1:4]], stdin=subprocess.DEVNULL,
                          stdout=subprocess.PIPE, stderr=subprocess.DEVNULL)
ready = worker.stdout.readline().strip() == b"ready"
if not ready:
    worker.kill()
print(worker.pid if ready else 0, flush=True)
"""


class GenerationTests(unittest.TestCase):
    def setUp(self):
        temporary = TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name).resolve()
        self.replace(generate, "ROOT", self.root)
        settings = patch.dict(os.environ)  # the device switches of the machine running the tests do not interfere
        settings.start()
        self.addCleanup(settings.stop)
        for name in ("SCRAWLER_DEVICE", "SCRAWLER_DISABLE_MKLDNN"):
            os.environ.pop(name, None)
        self.job = self.root / "generations" / "задача"  # non-ASCII on purpose
        self.work = self.job / "work"
        self.first, self.second = self.page(self.work, "page_01.txt"), self.page(self.work, "page_02.txt")
        self.python = runtime.environment_python(self.root / "model/.venv")
        self.python.parent.mkdir(parents=True)
        self.python.touch()
        self.uv, self.node = self.tool("bin", "uv"), self.tool("node", "node")
        self.record = self.root / ".scrawler-install.json"
        self.record.write_text(json.dumps({"tools": {"uv": str(self.uv), "node": str(self.node)}}), encoding="utf-8")
        self.sample, self.transcription = self.root / "sample.npy", self.root / "sample.txt"
        self.pair = ["--reference", str(self.sample), "--reference-text", str(self.transcription)]
        for path in (self.sample, self.transcription):
            path.write_bytes(b"sample")

    def replace(self, owner, name, value):
        patched = patch.object(owner, name, value)
        patched.start()
        self.addCleanup(patched.stop)

    def page(self, work, name):
        work.mkdir(parents=True, exist_ok=True)
        path = work / name
        path.write_text(PAGE, encoding="utf-8")
        return path

    def tool(self, folder, name):
        """A program that install.py recorded."""
        path = self.root / folder / (name + (".exe" if os.name == "nt" else ""))
        path.parent.mkdir(exist_ok=True)
        path.touch()
        if os.name != "nt":
            path.chmod(0o755)
        return path

    def enter(self, folder):
        """Make folder the current directory until the test ends."""
        previous = os.getcwd()
        os.chdir(folder)
        self.addCleanup(os.chdir, previous)  # runs before the temporary folder is removed

    def quiet(self):
        """Output that main() cannot reconfigure: the streams of the test runner stay as they are."""
        stdout, stderr = io.StringIO(), io.StringIO()
        stack = contextlib.ExitStack()
        stack.enter_context(contextlib.redirect_stdout(stdout))
        stack.enter_context(contextlib.redirect_stderr(stderr))
        return stack, stdout, stderr

    def generate(self, *arguments, codes=(0, 0), observe=None):
        """main() with the children recorded -> (exit code, stderr, [(command, environment, options)])."""
        calls, codes = [], iter(codes)

        def run(command, env=None, **options):
            if observe is not None:
                observe(command)
            calls.append((command, env, options))
            return subprocess.CompletedProcess(command, next(codes, 0))

        stack, _, stderr = self.quiet()
        with stack, patch.object(subprocess, "run", run):
            code = generate.main([*arguments])
        return code, stderr.getvalue(), calls

    def test_one_work_folder_and_the_default_options(self):
        before = dict(os.environ)
        code, stderr, calls = self.generate("--input", str(self.work), *self.pair)
        self.assertEqual((code, stderr), (0, ""))
        ink, export = calls[0][0], calls[1][0]
        self.assertEqual(ink[4:-4], [str(self.work)])
        self.assertEqual(export[11:], [str(self.work), "--seed", "42", "--margin-mm", "6", "--check-seeds", "0"])
        self.assertEqual(dict(os.environ), before)  # only the children get the changed environment

    def test_a_folder_with_another_name_is_rejected(self):
        draft = self.page(self.job / "draft", "page_01.txt").parent
        code, stderr, calls = self.generate("--input", str(draft), *self.pair)
        self.assertEqual((code, calls), (1, []))
        self.assertEqual(stderr, "ERROR: Place the input TXT files in the work folder of a generation job.\n")

    def test_folder_case_follows_the_file_system(self):
        work = self.page(self.root / "generations" / "other" / "Work", "page_01.txt").parent
        code, _, calls = self.generate("--input", str(work), *self.pair)
        self.assertEqual(code, 0 if os.name == "nt" else 1)  # Windows treats Work and work as one folder name
        self.assertEqual(len(calls), 2 if os.name == "nt" else 0)

    def test_explicit_files_of_one_work_folder_keep_their_order(self):
        code, _, calls = self.generate("--input", str(self.second), str(self.first), *self.pair)
        self.assertEqual(code, 0)
        self.assertEqual(calls[0][0][4:-4], [str(self.second), str(self.first)])
        self.assertEqual(calls[1][0][11:-6], [str(self.second), str(self.first)])

    def test_files_from_different_work_folders_are_rejected(self):
        other = self.page(self.root / "generations" / "other" / "work", "page_01.txt")
        code, stderr, calls = self.generate("--input", str(self.first), str(other), *self.pair)
        self.assertEqual((code, calls), (1, []))
        self.assertEqual(stderr, "ERROR: All source files of one task must be in the same work folder.\n")

    def test_a_folder_among_files_is_rejected(self):
        for items in ([self.first, self.work], [self.work, self.first]):
            code, stderr, calls = self.generate("--input", *map(str, items), *self.pair)
            self.assertEqual((code, calls), (1, []))
            self.assertEqual(stderr, "ERROR: Pass either one work directory or explicit source files.\n")

    def test_a_file_outside_a_work_folder_is_rejected(self):
        outside = self.page(self.job, "page_01.txt")
        code, stderr, calls = self.generate("--input", str(outside), *self.pair)
        self.assertEqual((code, calls), (1, []))
        self.assertEqual(stderr, "ERROR: Place the input in the work folder of a generation job.\n")

    def test_a_missing_input_is_rejected(self):
        missing = self.work / "page_03.txt"
        code, stderr, calls = self.generate("--input", str(missing), *self.pair)
        self.assertEqual((code, calls), (1, []))
        self.assertEqual(stderr, f"ERROR: Source not found: {missing}\n")

    def test_an_existing_output_is_kept_unless_nothing_is_exported(self):
        output = self.job / "output"
        output.mkdir()
        (output / "pages.pdf").write_bytes(b"kept")
        code, stderr, calls = self.generate("--input", str(self.work), *self.pair)
        self.assertEqual((code, calls), (1, []))
        self.assertEqual(stderr, f"ERROR: {output} already exists. Move it into work to preserve it "
                                 "before exporting again.\n")
        code, _, calls = self.generate("--input", str(self.work), "--check-only", *self.pair)
        self.assertEqual((code, calls[1][0][-1]), (0, "--check-only"))  # the last argument of export.py
        self.assertEqual((output / "pages.pdf").read_bytes(), b"kept")

    def test_margin_must_be_between_5_and_15(self):
        for margin in ("4.9", "15.1", "nan"):
            code, stderr, calls = self.generate("--input", str(self.work), "--margin-mm", margin, *self.pair)
            self.assertEqual((code, calls), (1, []))
            self.assertEqual(stderr, "ERROR: --margin-mm must be between 5 and 15.\n")
        for margin, argument in (("5", "5"), ("6", "6"), ("6.25", "6.25"), ("7.5", "7.5"), ("15", "15")):
            code, _, calls = self.generate("--input", str(self.work), "--margin-mm", margin, *self.pair)
            self.assertEqual(code, 0)
            self.assertEqual(calls[1][0][-3], argument)  # invariant, without a trailing .0

    def test_size_factor_and_density_keep_the_scale_and_come_together(self):
        for option in (["--size-factor", "0.97"], ["--density", "0.88"]):
            code, stderr, calls = self.generate("--input", str(self.work), *option, *self.pair)
            self.assertEqual((code, calls), (1, []))
            self.assertEqual(stderr, "ERROR: Pass --size-factor and --density together.\n")
        code, stderr, calls = self.generate("--input", str(self.work), "--size-factor", "0.97", "--density", "1",
                                            "--check-only", *self.pair)
        self.assertEqual((code, stderr), (0, ""))
        self.assertEqual(calls[0][0][-4:], ["--ref", str(self.sample), "--ref-text", str(self.transcription)])
        self.assertEqual(calls[1][0][-5:], ["--size-factor", "0.97", "--density", "1", "--check-only"])
        code, _, calls = self.generate("--input", str(self.work), "--size-factor", "0.9200", "--density", "0.800",
                                       *self.pair)
        self.assertEqual(code, 0)
        self.assertEqual(calls[1][0][-4:], ["--size-factor", "0.92", "--density", "0.8"])  # invariant, without zeros

    def test_the_server_pid_is_passed_to_the_handwriting_process(self):
        code, stderr, calls = self.generate("--input", str(self.work), *self.pair, "--server-pid", "123")
        self.assertEqual((code, stderr), (0, ""))
        self.assertEqual(calls[0][0][2:7], ["--launcher-pid", str(os.getpid()), "--server-pid", "123", str(self.work)])
        self.assertEqual(calls[1][0][-7:], [str(self.work), "--seed", "42", "--margin-mm", "6", "--check-seeds", "0"])
        for value in ("0", "-1"):
            code, stderr, calls = self.generate("--input", str(self.work), *self.pair, "--server-pid", value)
            self.assertEqual((code, calls), (1, []))
            self.assertEqual(stderr, "ERROR: --server-pid must be a process ID.\n")

    def test_stage_commands_and_the_child_environment(self):
        with patch.dict(os.environ, {"SCRAWLER_TEST": "kept"}):
            code, _, calls = self.generate("--input", str(self.second), str(self.first), *self.pair,
                                           "--seed", "7", "--margin-mm", "7.5", "--check-seeds", "3")
        self.assertEqual(code, 0)
        ink, export = calls[0][0], calls[1][0]
        self.assertEqual(ink, [str(self.python), str(generate.TOOLS / "ink_worker.py"), "--launcher-pid",
                               str(os.getpid()), str(self.second), str(self.first),
                               "--ref", str(self.sample), "--ref-text", str(self.transcription)])
        self.assertEqual(export, [str(self.uv), *runtime.EXPORT, str(generate.TOOLS / "export.py"), str(self.second),
                                  str(self.first), "--seed", "7", "--margin-mm", "7.5", "--check-seeds", "3"])
        self.assertIs(calls[0][1], calls[1][1])
        folders = os.pathsep.join([str(self.uv.parent), str(self.node.parent)]) + os.pathsep
        for command, environment, options in calls:
            self.assertEqual(options, {})  # the children write to the streams of this process
            self.assertEqual(environment["PYTHONUTF8"], "1")
            self.assertEqual(environment["SCRAWLER_TEST"], "kept")
            self.assertIsNot(environment, os.environ)
            self.assertEqual(environment["PATH"], runtime.search_path(self.record))
            self.assertTrue(environment["PATH"].startswith(folders), environment["PATH"])

    def test_a_failing_stage_sets_the_exit_code_and_stops_the_next_stage(self):
        failing = [sys.executable, "-c", "import sys; sys.exit(3)"]
        for number, message in enumerate(("Handwriting generation failed (3).", "Layout or export failed (3).")):
            commands = []

            def run(command, env=None, **options):
                commands.append(command)
                return RUN(failing, env=env) if len(commands) == number + 1 else subprocess.CompletedProcess(command, 0)

            stderr = io.StringIO()
            with patch.object(subprocess, "run", run), contextlib.redirect_stderr(stderr):
                code = generate.main(["--input", str(self.work), *self.pair])
            self.assertEqual((code, len(commands)), (3, number + 1))
            self.assertEqual(stderr.getvalue(), f"ERROR: {message}\n")

    def test_a_handwriting_process_killed_by_a_signal_gets_one_more_attempt_on_the_cpu(self):
        def attempts(codes):
            """main() with children that exit with the given codes -> (exit code, stderr, [(command, environment)])."""
            calls, codes = [], iter(codes)

            def run(command, env=None, **options):
                calls.append((command, dict(env)))  # a copy: the retry changes the environment object
                return subprocess.CompletedProcess(command, next(codes, 0))

            stack, _, stderr = self.quiet()
            with stack, patch.object(subprocess, "run", run):
                code = generate.main(["--input", str(self.work), *self.pair])
            return code, stderr.getvalue(), calls

        with patch.object(sys, "platform", "darwin"):  # Apple Silicon, where the Metal accelerator aborts
            code, stderr, calls = attempts([-6, 0, 0])
            self.assertEqual((code, len(calls)), (0, 3))  # the first attempt, the attempt on the CPU, the export
            self.assertNotIn("SCRAWLER_DEVICE", calls[0][1])
            self.assertEqual([call[1]["SCRAWLER_DEVICE"] for call in calls[1:]], ["cpu", "cpu"])
            self.assertEqual(calls[0][0], calls[1][0])
            self.assertIn("The handwriting process was stopped by a signal. One more attempt on the CPU: "
                          "SCRAWLER_DEVICE=cpu", stderr)

            with patch.dict(os.environ, {"SCRAWLER_DEVICE": "mps"}):  # the device chosen by the user is respected
                code, stderr, calls = attempts([-6])
            self.assertEqual((code, len(calls)), (1, 1))
            self.assertEqual(stderr, "ERROR: Handwriting generation failed (-6).\n")

            with patch.dict(os.environ, {"SCRAWLER_DEVICE": ""}):  # an empty variable leaves the choice automatic
                code, _, calls = attempts([-6, 0, 0])
            self.assertEqual((code, len(calls)), (0, 3))

            code, stderr, calls = attempts([0, -6])
            self.assertEqual((code, len(calls)), (1, 2))  # the export is not started again
            self.assertEqual(stderr, "ERROR: Layout or export failed (-6).\n")

        with patch.object(sys, "platform", "linux"):  # elsewhere a signal is an ordinary failure
            code, stderr, calls = attempts([-6])
            self.assertEqual((code, len(calls)), (1, 1))
            self.assertEqual(stderr, "ERROR: Handwriting generation failed (-6).\n")

    def test_interrupt_and_a_malformed_command_line(self):
        def interrupted(command, env=None, **options):
            raise KeyboardInterrupt

        stack, _, stderr = self.quiet()
        with stack, patch.object(subprocess, "run", interrupted):
            self.assertEqual(generate.main(["--input", str(self.work), *self.pair]), 130)
            self.assertEqual(stderr.getvalue(), "")  # no traceback
            with self.assertRaises(SystemExit) as stopped:  # argparse: --input is required
                generate.main(["--margin-mm", "6"])
        self.assertEqual(stopped.exception.code, 2)
        self.assertIn("the following arguments are required: --input", stderr.getvalue())

    def test_the_model_environment_and_uv_must_be_installed(self):
        self.python.unlink()
        code, stderr, calls = self.generate("--input", str(self.work), *self.pair)
        self.assertEqual((code, calls), (1, []))
        self.assertEqual(stderr, f"ERROR: The model environment is missing: {self.python}. "
                                 "Run install.py; see INSTALL.md.\n")
        self.python.touch()
        self.record.unlink()
        empty = self.root / "empty"
        empty.mkdir()
        with patch.dict(os.environ, {"PATH": str(empty)}):
            code, stderr, calls = self.generate("--input", str(self.work), *self.pair)
        self.assertEqual((code, calls), (1, []))
        self.assertEqual(stderr, "ERROR: uv was not found. Install it as described in INSTALL.md.\n")

    def test_an_explicit_reference_pair_is_used_as_given(self):
        self.enter(self.root)
        code, stderr, calls = self.generate("--input", str(self.work), "--reference", "sample.npy",
                                            "--reference-text", "sample.txt")
        self.assertEqual((code, stderr), (0, ""))
        self.assertEqual(calls[0][0][-4:], ["--ref", str(self.sample), "--ref-text", str(self.transcription)])
        self.sample.unlink()
        code, stderr, calls = self.generate("--input", str(self.work), *self.pair)
        self.assertEqual((code, calls), (1, []))
        self.assertEqual(stderr, f"ERROR: Handwriting reference is missing: {self.sample}\n")

    def test_reference_options_must_come_together(self):
        for option in (self.pair[:2], self.pair[2:]):
            code, stderr, calls = self.generate("--input", str(self.work), *option)
            self.assertEqual((code, calls), (1, []))
            self.assertEqual(stderr, "ERROR: Pass --reference and --reference-text together.\n")

    def test_the_personal_pair_is_used_when_it_is_complete(self):
        references = self.root / "references"
        references.mkdir()
        (references / "my_line.npy").touch()
        code, stderr, calls = self.generate("--input", str(self.work))  # without the text there is no pair
        self.assertEqual((code, calls), (1, []))
        self.assertIn("No references/my_line", stderr)
        (references / "my_line.txt").write_text("Мой образец", encoding="utf-8")
        code, stderr, calls = self.generate("--input", str(self.work))
        self.assertEqual((code, stderr), (0, ""))
        self.assertEqual(calls[0][0][-4:], ["--ref", str(references / "my_line.npy"),
                                           "--ref-text", str(references / "my_line.txt")])

    def test_the_public_sample_is_used_with_a_temporary_transcription(self):
        examples = self.root / "model" / "examples"
        examples.mkdir(parents=True)
        (examples / "ref_hwr200.npy").touch()
        (examples / "ref_hwr200.json").write_text(json.dumps({"text": "Публичная строка", "writer": "hwr200_w133"}),
                                                  encoding="utf-8")
        seen = []

        def observe(command):
            if "--ref" in command:
                seen.append((command[-3], Path(command[-1]), Path(command[-1]).read_bytes()))

        code, stderr, calls = self.generate("--input", str(self.work), observe=observe)
        self.assertEqual((code, len(calls)), (0, 2))
        [(sample, transcription, content)] = seen
        self.assertEqual(sample, str(examples / "ref_hwr200.npy"))
        self.assertEqual(content, "Публичная строка".encode("utf-8"))  # UTF-8 without BOM
        self.assertFalse(transcription.exists())  # the temporary file lived for the run
        self.assertEqual(stderr.count("\n"), 1)
        self.assertIn(f"No references/my_line.npy and my_line.txt pair was found: the public sample {sample} is used.",
                      stderr)

    def test_a_missing_public_sample_is_an_error(self):
        examples = self.root / "model" / "examples"
        examples.mkdir(parents=True)
        (examples / "ref_hwr200.npy").touch()
        code, stderr, calls = self.generate("--input", str(self.work))
        self.assertEqual((code, calls), (1, []))
        self.assertEqual(stderr, "ERROR: No references/my_line.npy and my_line.txt pair and no public "
                                 "model/examples/ref_hwr200 sample were found. Pass --reference and --reference-text.\n")
        (examples / "ref_hwr200.json").write_text(json.dumps({"writer": "hwr200_w133"}), encoding="utf-8")
        code, stderr, calls = self.generate("--input", str(self.work))
        self.assertEqual((code, calls), (1, []))
        self.assertEqual(stderr, f"ERROR: The public sample {examples / 'ref_hwr200.json'} has no transcription.\n")

    def test_messages_with_non_ascii_text_are_written_in_utf8(self):
        streams = [io.TextIOWrapper(io.BytesIO(), encoding="cp1251") for _ in range(2)]
        self.replace(sys, "stdout", streams[0])
        self.replace(sys, "stderr", streams[1])
        missing = self.root / "ワーク"  # cannot be written in cp1251 at all
        self.assertEqual(generate.main(["--input", str(missing), *self.pair]), 1)
        for stream in streams:
            self.assertEqual(stream.encoding, "utf-8")
            stream.flush()
        self.assertEqual(streams[0].buffer.getvalue(), b"")
        self.assertEqual(streams[1].buffer.getvalue().decode("utf-8").splitlines(),
                         [f"ERROR: Source not found: {missing}"])


class LauncherMonitorTests(unittest.TestCase):
    def test_scrawler_disable_mkldnn_is_read_from_the_environment(self):
        values = ("1", " true ", "YES", "on", "", "0", "false", "off")
        self.assertEqual([ink_worker.wants_no_mkldnn({"SCRAWLER_DISABLE_MKLDNN": value}) for value in values],
                         [True, True, True, True, False, False, False, False])
        self.assertFalse(ink_worker.wants_no_mkldnn({}))

    @unittest.skipUnless(find_spec("torch"), "needs PyTorch, which only the model environment has")
    def test_the_switch_turns_one_dnn_off_in_the_model_process(self):
        import torch

        self.addCleanup(setattr, torch.backends.mkldnn, "enabled", True)
        with patch.dict(os.environ, {"SCRAWLER_DISABLE_MKLDNN": "1"}):
            ink_worker.disable_mkldnn_if_requested()
            self.assertFalse(torch.backends.mkldnn.enabled)
        with patch.dict(os.environ, {"SCRAWLER_DISABLE_MKLDNN": "0"}):
            ink_worker.disable_mkldnn_if_requested()
            self.assertFalse(torch.backends.mkldnn.enabled)  # the switch never turns oneDNN back on

    def test_a_posix_worker_without_its_launcher_exits_at_once(self):
        with patch.object(sys, "platform", "linux"), patch("os.getppid", return_value=1):
            with self.assertRaises(SystemExit) as stopped:
                ink_worker.stop_with_launcher(7)
        self.assertEqual(str(stopped.exception), "The handwriting launcher has already exited.")

    def test_a_posix_worker_watches_its_launcher_and_exits_130_when_it_is_gone(self):
        exited, made = threading.Event(), []

        def monitor(*arguments, **options):
            made.append(threading.Thread(*arguments, **options))
            return made[-1]

        with patch.object(sys, "platform", "linux"), patch("os.getppid", side_effect=[7, 1]) as parent, \
                patch("os._exit", side_effect=lambda code: exited.set()) as gone, \
                patch.object(ink_worker, "Thread", monitor), patch.object(ink_worker.time, "sleep"):
            ink_worker.stop_with_launcher(7)
            self.assertTrue(exited.wait(10), "the monitor did not notice the new parent process")
        self.assertEqual([(thread.name, thread.daemon) for thread in made], [("Scrawler launcher monitor", True)])
        self.assertEqual(parent.call_count, 2)  # one check at the start, one in the thread
        gone.assert_called_once_with(130)

    def test_a_posix_worker_whose_server_is_gone_exits_at_once(self):
        with patch.object(sys, "platform", "linux"), patch("os.getppid", return_value=7), \
                patch("os.kill", side_effect=ProcessLookupError) as probe:  # os.kill on Windows would end the process
            with self.assertRaises(SystemExit) as stopped:
                ink_worker.stop_with_launcher(7, server=9)
        self.assertEqual(str(stopped.exception), "The MCP server has already exited.")
        probe.assert_called_once_with(9, 0)

    def test_a_posix_worker_watches_the_server_and_exits_130_when_it_is_gone(self):
        exited, made = threading.Event(), []

        def monitor(*arguments, **options):
            made.append(threading.Thread(*arguments, **options))
            return made[-1]

        with patch.object(sys, "platform", "linux"), patch("os.getppid", return_value=7), \
                patch("os.kill", side_effect=[None, None, PermissionError, ProcessLookupError]) as probe, \
                patch("os._exit", side_effect=lambda code: exited.set()) as gone, \
                patch.object(ink_worker, "Thread", monitor), patch.object(ink_worker.time, "sleep"):
            ink_worker.stop_with_launcher(7, server=9)
            self.assertTrue(exited.wait(10), "the monitor did not notice that the server was gone")
        self.assertEqual([(thread.name, thread.daemon) for thread in made], [("Scrawler launcher monitor", True)])
        self.assertEqual([call.args for call in probe.call_args_list], [(9, 0)] * 4)  # the start, then every 0.5 s
        gone.assert_called_once_with(130)

    def test_a_posix_worker_ends_with_its_launcher_whatever_the_server_does(self):
        exited = threading.Event()

        def monitor(*arguments, **options):
            return threading.Thread(*arguments, **options)

        with patch.object(sys, "platform", "linux"), patch("os.getppid", side_effect=[7, 1]), \
                patch("os.kill") as probe, patch("os._exit", side_effect=lambda code: exited.set()) as gone, \
                patch.object(ink_worker, "Thread", monitor), patch.object(ink_worker.time, "sleep"):
            ink_worker.stop_with_launcher(7, server=9)
            self.assertTrue(exited.wait(10), "the monitor did not notice that the launcher was gone")
        self.assertEqual(probe.call_count, 1)  # the server is probed once at the start; the loop stops at the launcher
        gone.assert_called_once_with(130)

    @unittest.skipUnless(os.name == "posix", "only POSIX gives an orphan another parent process")
    def test_an_orphaned_posix_worker_process_exits_with_130(self):
        with TemporaryDirectory() as directory:
            report = Path(directory) / "exit-code"
            tools = Path(ink_worker.__file__).resolve().parent
            started = RUN([sys.executable, "-X", "utf8", "-B", "-c", ORPHAN_LAUNCHER, ORPHAN_WORKER,
                           str(tools), str(report)], capture_output=True, text=True, timeout=60)
            self.assertEqual(started.returncode, 0, started.stderr)
            pid = int(started.stdout.strip())
            self.assertNotEqual(pid, 0, "the worker did not start")
            try:
                deadline = time.monotonic() + 20
                while not report.exists() and time.monotonic() < deadline:
                    time.sleep(0.1)
                self.assertEqual(report.read_text() if report.exists() else "", "130")
            finally:
                if not report.exists():  # the worker is still asleep: do not leave it behind
                    with contextlib.suppress(ProcessLookupError):
                        os.kill(pid, getattr(signal, "SIGKILL", signal.SIGTERM))


if __name__ == "__main__":
    unittest.main()
