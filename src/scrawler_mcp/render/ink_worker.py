"""Run the handwriting model while its parent process exists.

Copyright 2026 Scrawler MCP contributors.
"""

import argparse
import ctypes
import os
import runpy
import sys
import time
from collections.abc import Mapping
from importlib import import_module
from threading import Thread

if sys.platform == "win32":
    from ctypes import wintypes


def stop_with_launcher(pid: int) -> None:
    """Exit when the parent process disappears.

    Raises:
        SystemExit: The launcher has already exited.
        WinError: Windows could not open the launcher process.
        RuntimeError: Python lacks Windows process handle support.

    """
    if sys.platform != "win32":
        # Linux and macOS have no process handle: the launcher is the
        # direct parent, and an orphan gets another one.
        if os.getppid() != pid:
            msg = "The handwriting launcher has already exited."
            raise SystemExit(msg)

        def wait_for_launcher() -> None:
            while os.getppid() == pid:
                time.sleep(0.5)
            # The cache is written by atomic replacement. An orphaned
            # worker can exit immediately.
            os._exit(130)

        Thread(
            target=wait_for_launcher,
            name="Scrawler launcher monitor",
            daemon=True,
        ).start()
        return
    synchronize = 0x00100000
    infinite = 0xFFFFFFFF
    wait_timeout = 258
    if not (
        hasattr(ctypes, "WinDLL")
        and hasattr(ctypes, "WinError")
        and hasattr(ctypes, "get_last_error")
    ):
        msg = "Monitoring the launcher requires Windows process handles"
        raise RuntimeError(msg)
    kernel = ctypes.WinDLL("kernel32", use_last_error=True)
    kernel.OpenProcess.argtypes = (
        wintypes.DWORD,
        wintypes.BOOL,
        wintypes.DWORD,
    )
    kernel.OpenProcess.restype = wintypes.HANDLE
    kernel.WaitForSingleObject.argtypes = (wintypes.HANDLE, wintypes.DWORD)
    kernel.WaitForSingleObject.restype = wintypes.DWORD
    kernel.CloseHandle.argtypes = (wintypes.HANDLE,)
    kernel.CloseHandle.restype = wintypes.BOOL
    inherit_handle = False
    handle = kernel.OpenProcess(synchronize, inherit_handle, pid)
    if not handle:
        raise ctypes.WinError(ctypes.get_last_error())
    if kernel.WaitForSingleObject(handle, 0) != wait_timeout:
        kernel.CloseHandle(handle)
        msg = "The handwriting launcher has already exited."
        raise SystemExit(msg)

    def wait_for_launcher() -> None:
        result = kernel.WaitForSingleObject(handle, infinite)
        kernel.CloseHandle(handle)
        if result == 0:
            # The cache is written by atomic replacement. An orphaned
            # worker can exit immediately and Windows releases its CUDA
            # context.
            os._exit(130)

    Thread(
        target=wait_for_launcher, name="Scrawler launcher monitor", daemon=True
    ).start()


def wants_no_mkldnn(environ: Mapping[str, str]) -> bool:
    """Read the CPU compatibility switch.

    Returns:
        Whether to disable oneDNN for this worker.

    """
    return environ.get("SCRAWLER_DISABLE_MKLDNN", "").strip().lower() in {
        "1",
        "true",
        "yes",
        "on",
    }


def disable_mkldnn_if_requested() -> None:
    """SCRAWLER_DISABLE_MKLDNN=1: oneDNN stays off for this process.

    Some virtual machines report an ARM processor on which the LSTM
    of the recogniser fails with "could not create a primitive";
    the generic CPU kernels work there.
    """
    if wants_no_mkldnn(os.environ):
        torch = import_module("torch")

        torch.backends.mkldnn.set_flags(False)


def main() -> None:
    """Start the launcher monitor before loading the model."""
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument("--launcher-pid", type=int, required=True)
    args, ink_args = parser.parse_known_args()
    stop_with_launcher(args.launcher_pid)
    disable_mkldnn_if_requested()
    sys.argv[1:] = ink_args

    runpy.run_module("scrawler_mcp.render.ink", run_name="__main__")


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        raise SystemExit(130) from None
