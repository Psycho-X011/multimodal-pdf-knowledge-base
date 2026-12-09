from contextlib import AsyncExitStack
from pathlib import Path
import sys
import os

from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client


PROJECT_ROOT = Path(__file__).resolve().parents[1]


class MCPClient:

    def __init__(self):
        self.session = None
        self.exit_stack = AsyncExitStack()
        self.connected = False

    async def connect(self):

        if self.connected:
            return

        server_params = StdioServerParameters(
            command=sys.executable,
            args=["-m", "mcp_server.server"],
            cwd=str(PROJECT_ROOT),
            # MCP's default environment omits application settings. Inherit
            # locally so staging/provider settings reach the child process.
            env=dict(os.environ),
        )

        try:
            read, write = await self.exit_stack.enter_async_context(
                stdio_client(server_params)
            )

            self.session = await self.exit_stack.enter_async_context(
                ClientSession(read, write)
            )

            await self.session.initialize()

            self.connected = True

            print("Connected to MCP Server.", file=sys.stderr)

        except Exception:
            await self.exit_stack.aclose()
            raise

    async def list_tools(self):

        if not self.connected:
            raise RuntimeError("MCP Client is not connected.")

        result = await self.session.list_tools()

        return result.tools

    async def call_tool(
        self,
        tool_name: str,
        arguments: dict
    ):

        if not self.connected:
            raise RuntimeError("MCP Client is not connected.")

        result = await self.session.call_tool(
            tool_name,
            arguments
        )

        output = []

        for item in result.content:

            if hasattr(item, "text"):
                output.append(item.text)

        if result.isError:
            raise RuntimeError(
                "\n".join(output) or "MCP tool execution failed."
            )

        if not output and result.structuredContent is not None:
            return str(result.structuredContent)

        return "\n".join(output)

    async def close(self):

        if self.exit_stack is not None:
            await self.exit_stack.aclose()

        self.session = None
        self.connected = False

        print("MCP Client disconnected.", file=sys.stderr)
