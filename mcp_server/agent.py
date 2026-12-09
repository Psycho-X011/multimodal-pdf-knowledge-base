import asyncio
import json
import re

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

    GREETING_PATTERNS = {
        "hi",
        "hello",
        "hey",
        " سلام",
        "سلام",
        "درود",
        "صبح بخیر",
        "شب بخیر"
    }

    NON_DOCUMENT_PREFIXES = (
        "general:",
        "non-document:",
        "without pdf:",
        "write a poem",
        "tell me a joke",
        "translate:",
        "code:",
        "خارج از اسناد:",
        "بدون pdf:",
        "بدون استفاده از pdf:"
    )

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

    @classmethod
    def is_greeting(cls, question):

        normalized = re.sub(
            r"[!?.,؛،]+$",
            "",
            question.strip().casefold()
        )

        return normalized in cls.GREETING_PATTERNS

    @classmethod
    def is_explicit_non_document_task(cls, question):

        normalized = question.strip().casefold()

        return normalized.startswith(cls.NON_DOCUMENT_PREFIXES)

    async def _ask_without_pdf(self, question):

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

        response = await asyncio.to_thread(
            self.llm.chat_with_tools,
            messages,
            []
        )

        return response.content or (
            "The model returned an empty response."
        )

    @staticmethod
    def _format_pdf_result(result):

        try:
            data = json.loads(result)
        except (TypeError, json.JSONDecodeError):
            return result

        if not isinstance(data, dict):
            return result

        answer = data.get("answer") or (
            "The PDF retrieval tool returned no answer."
        )
        status = data.get(
            "grounding_status",
            "pdf_supported"
        )

        labels = {
            "pdf_supported": "PDF-supported answer",
            "partial_pdf_and_general": (
                "PDF-supported information and clearly labeled general knowledge"
            ),
            "general_fallback": "General knowledge fallback"
        }

        heading = labels.get(status, "PDF retrieval result")
        output = f"{heading}:\n{answer}"

        citations = []

        for source in data.get("sources", []):

            metadata = source.get("metadata", {})
            document = metadata.get("document")
            page_start = metadata.get("page_start")
            page_end = metadata.get("page_end", page_start)

            if not document or page_start is None:
                continue

            if page_end is None or page_end == page_start:
                citation = f"{document}, p. {page_start}"
            else:
                citation = f"{document}, pp. {page_start}-{page_end}"

            if citation not in citations:
                citations.append(citation)

        if citations:
            output += "\n\nPDF sources:\n" + "\n".join(
                f"- {citation}"
                for citation in citations
            )

        return output

    async def _ask_with_tool_loop(self, question):
        """Preserve the legacy MCP tool-calling path for compatibility."""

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

            if not tool_calls:
                return response.content or (
                    "The model returned an empty response."
                )

            messages.append(response)

            for tool_call in tool_calls:

                function = tool_call.function
                tool_name = function.name
                arguments = self._parse_arguments(
                    function.arguments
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

                messages.append({
                    "role": "tool",
                    "tool_name": tool_name,
                    "content": result
                })

        raise RuntimeError(
            f"Maximum tool execution rounds "
            f"({MAX_TOOL_ROUNDS}) exceeded."
        )

    async def ask(self, question: str, *, answer_mode="pdf_first",
                  document=None, profile="balanced", structured=False):

        if not self.connected:
            raise RuntimeError(
                "Agent is not initialized. Call start() first."
            )

        if not question or not question.strip():
            raise ValueError("Question cannot be empty.")
        if answer_mode not in {"pdf_first", "pdf_only", "general"}:
            raise ValueError("Unsupported answer mode.")
        if profile not in {"fast", "balanced", "high_accuracy"}:
            raise ValueError("Unsupported processing profile.")

        if (
            self.is_greeting(question)
            or self.is_explicit_non_document_task(question)
            or answer_mode == "general"
        ):
            answer = await self._ask_without_pdf(question)
            if answer_mode == "general":
                answer = "دانش عمومی (بدون استناد به PDF):\n" + answer
            if structured:
                return {"answer": answer, "sources": [],
                        "grounding_status": "general" if answer_mode == "general" else "non_document",
                        "retrieval_attempts": 0}
            return answer

        if "ask_pdf" not in self.available_tool_names:
            raise RuntimeError(
                "Mandatory PDF retrieval tool is unavailable."
            )

        # Deterministic PDF-first enforcement. The answer cannot bypass
        # retrieval merely because the model returned no tool call.
        arguments = {"question": question.strip()}
        if answer_mode != "pdf_first":
            arguments["answer_mode"] = answer_mode
        if document:
            arguments["document"] = document
        if profile != "balanced":
            arguments["profile"] = profile
        result = await self.mcp_client.call_tool(
            tool_name="ask_pdf",
            arguments=arguments
        )
        if structured:
            try:
                data = json.loads(result)
            except (TypeError, json.JSONDecodeError):
                data = None
            if not isinstance(data, dict):
                return {"answer": "پاسخ معتبر از ابزار بازیابی دریافت نشد.",
                        "grounding_status": "error", "sources": []}
            return data
        return self._format_pdf_result(result)

    async def close(self):

        try:
            await self.mcp_client.close()

        finally:
            self.llm.close()
            self.connected = False
