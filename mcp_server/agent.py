import asyncio
import json

from llm.llm_factory import create_llm_provider
from mcp_server.client import MCPClient


MAX_TOOL_ROUNDS = 8
MAX_TOOL_OUTPUT_LENGTH = 20000


SYSTEM_PROMPT = """
You are an intelligent PDF Knowledge Base assistant.

You have access to tools provided by an MCP server.

RULES:

- Use list_documents when asked about available documents.
- Use get_document_info for document metadata and statistics.
- Use search_documents for semantic searches and relevant passages.
- Use ask_pdf for questions requiring information from PDF documents.
- Use MCP tools whenever document-specific information is requested.
- Never invent document contents.
- Never claim a tool was executed unless it actually was.
- Use tool results as the source of truth.
- If documents do not contain sufficient information, say so.
- Do not present general model knowledge as information from PDFs.
- Respond in the same language as the user.
"""


class ToolCallingAgent:

    def __init__(self):
        self.llm = create_llm_provider(
            provider_env="MCP_LLM_PROVIDER"
        )

        self.mcp_client = MCPClient()
        self.tools = []
        self.available_tool_names = set()
        self.connected = False

    async def start(self):

        if self.connected:
            return

        try:
            await self.mcp_client.connect()

            mcp_tools = await self.mcp_client.list_tools()

            self.tools = []
            self.available_tool_names = set()

            for tool in mcp_tools:

                self.available_tool_names.add(tool.name)

                self.tools.append({
                    "type": "function",
                    "function": {
                        "name": tool.name,
                        "description": tool.description or "",
                        "parameters": tool.inputSchema
                    }
                })

            self.connected = True

            print(
                f"\nMCP Agent initialized. "
                f"{len(self.tools)} tools available."
            )

            for tool in self.tools:
                print(f"  - {tool['function']['name']}")

        except Exception:
            await self.close()
            raise

    @staticmethod
    def _parse_arguments(arguments):

        if isinstance(arguments, dict):
            return arguments

        if isinstance(arguments, str):
            try:
                parsed = json.loads(arguments)

                if isinstance(parsed, dict):
                    return parsed

            except json.JSONDecodeError:
                pass

        return {}

    async def ask(self, question: str):

        if not self.connected:
            raise RuntimeError(
                "Agent is not initialized. Call start() first."
            )

        if not question or not question.strip():
            raise ValueError("Question cannot be empty.")

        messages = [
            {
                "role": "system",
                "content": SYSTEM_PROMPT
            },
            {
                "role": "user",
                "content": question.strip()
            }
        ]

        for _ in range(MAX_TOOL_ROUNDS):

            response = await asyncio.to_thread(
                self.llm.chat_with_tools,
                messages,
                self.tools
            )

            tool_calls = response.tool_calls or []
            print("MODEL RESPONSE:", response)
            print("TOOL CALLS:", tool_calls)

            # Model returned a final answer.
            if not tool_calls:
                return response.content or (
                    "The model returned an empty response."
                )

            # Preserve the original Ollama assistant message.
            messages.append(response)

            for tool_call in tool_calls:

                function = tool_call.function

                tool_name = function.name
                arguments = self._parse_arguments(
                    function.arguments
                )

                print(
                    f"\nExecuting MCP tool: {tool_name}",
                    flush=True
                )

                if tool_name not in self.available_tool_names:

                    result = json.dumps(
                        {
                            "error": "Unknown MCP tool.",
                            "tool": tool_name
                        },
                        ensure_ascii=False
                    )

                else:
                    try:
                        result = await self.mcp_client.call_tool(
                            tool_name=tool_name,
                            arguments=arguments
                        )

                    except Exception as error:
                        result = json.dumps(
                            {
                                "error": str(error),
                                "tool": tool_name
                            },
                            ensure_ascii=False
                        )

                if len(result) > MAX_TOOL_OUTPUT_LENGTH:
                    result = (
                        result[:MAX_TOOL_OUTPUT_LENGTH]
                        + "\n[Tool output truncated]"
                    )

                # Return the result to the model.
                messages.append({
                    "role": "tool",
                    "tool_name": tool_name,
                    "content": result
                })

        raise RuntimeError(
            f"Maximum tool execution rounds "
            f"({MAX_TOOL_ROUNDS}) exceeded."
        )

    async def close(self):

        try:
            await self.mcp_client.close()

        finally:
            self.llm.close()
            self.connected = False