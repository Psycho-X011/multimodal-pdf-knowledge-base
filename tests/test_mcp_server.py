import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from mcp_server.server import mcp


def main():

    print("MCP Server imported successfully.")

    tools = mcp._tool_manager.list_tools()

    print("\nAvailable MCP tools:")

    for tool in tools:
        print("-", tool.name)


if __name__ == "__main__":
    main()