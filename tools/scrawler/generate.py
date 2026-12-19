"""Start generation from the original command-line path.

Copyright 2026 Scrawler MCP contributors.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))

from scrawler_mcp.generate import main

if __name__ == "__main__":
    raise SystemExit(main())
