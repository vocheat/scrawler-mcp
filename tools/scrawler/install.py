"""Install from a checkout before the package is available.

Copyright 2026 Scrawler MCP contributors.
"""

import runpy
import sys
from pathlib import Path

if __name__ == "__main__":
    sys.dont_write_bytecode = True
    sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
    runpy.run_module("scrawler_mcp.install", run_name="__main__")
