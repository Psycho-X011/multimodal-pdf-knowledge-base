import asyncio
import sys
import json
from pathlib import Path

from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client


PROJECT_ROOT = Path(__file__).resolve().parents[1]

DOCUMENT_NAME = (
    "Key_Business_Analytics_The_60+_Tools_Every_Manager_Needs_to_Turn"
)


async def main():

    server_params = StdioServerParameters(
        command=sys.executable,
        args=["-m", "mcp_server.server"],
        cwd=str(PROJECT_ROOT)
    )

    async with stdio_client(server_params) as (read, write):

        async with ClientSession(read, write) as session:

            await session.initialize()

            print("\nMCP SERVER CONNECTED")

            # 1. List documents
            print("\n1. TESTING list_documents")

            result = await session.call_tool(
                "list_documents",
                {}
            )

            for item in result.content:
                print(item.text)

            # 2. Get document information
            print("\n2. TESTING get_document_info")

            result = await session.call_tool(
                "get_document_info",
                {
                    "document_name": DOCUMENT_NAME
                }
            )

            for item in result.content:
                print(item.text)

            # 3. Semantic search
            print("\n3. TESTING search_documents")

            result = await session.call_tool(
                "search_documents",
                {
                    "query": "What are the four Vs of Big Data?",
                    "limit": 3
                }
            )

            for item in result.content:
                print(item.text)

            # 4. RAG question answering
            print("\n4. TESTING ask_pdf")

            result = await session.call_tool(
                "ask_pdf",
                {
                    "question": "What are the four Vs of Big Data?"
                }
            )

            for item in result.content:
                print(item.text)

            print("\nALL MCP TESTS COMPLETED")


if __name__ == "__main__":
    asyncio.run(main())