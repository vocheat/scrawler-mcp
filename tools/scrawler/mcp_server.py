"""Keep existing stdio client configurations working.

Copyright 2026 Scrawler MCP contributors.
"""

from scrawler_mcp.mcp_server import server

if __name__ == "__main__":
    server.run(transport="stdio")
