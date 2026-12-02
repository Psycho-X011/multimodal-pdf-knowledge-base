import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from mcp_server.client import MCPClient

import asyncio


async def main():

    client = MCPClient()

    try:
        print("[1] Connecting...", flush=True)

        await client.connect()

        print("[2] Connected!", flush=True)

        # List available tools
        print("\n[3] AVAILABLE TOOLS")

        tools = await client.list_tools()

        for tool in tools:
            print(f"- {tool.name}")

        # Test 1: List Documents
        print("\n[4] LIST DOCUMENTS")

        result = await client.call_tool(
            "list_documents",
            {}
        )

        print(result)

        # Test 2: Get Document Info
        print("\n[5] DOCUMENT INFO")

        result = await client.call_tool(
            "get_document_info",
            {
                "document_name": "Key_Business_Analytics_The_60+_Tools_Every_Manager_Needs_to_Turn"
            }
        )

        print(result)

        # Test 3: Search Documents
        print("\n[6] SEARCH DOCUMENTS")

        result = await client.call_tool(
            "search_documents",
            {
                "query": "What are the four Vs of Big Data?",
                "top_k": 5
            }
        )

        print(result)

        # Test 4: Ask PDF
        print("\n[7] ASK PDF")

        result = await client.call_tool(
            "ask_pdf",
            {
                "question": "What are the four Vs of Big Data?"
            }
        )

        print(result)

    except Exception as error:
        print(f"\nERROR: {error}")
        raise

    finally:
        await client.close()


if __name__ == "__main__":
    asyncio.run(main())