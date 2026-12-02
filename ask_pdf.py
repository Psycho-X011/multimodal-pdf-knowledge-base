from dotenv import load_dotenv
load_dotenv()

import asyncio

from mcp_server.agent import ToolCallingAgent


async def main():

    agent = ToolCallingAgent()

    try:

        await agent.start()

        print("\n" + "=" * 60)
        print("PDF KNOWLEDGE BASE - MCP AGENT")
        print("=" * 60)

        print("\nAsk questions about your PDF documents.")
        print("Type 'exit' to quit.")

        while True:

            question = input("\nYou: ").strip()

            if question.lower() in ["exit", "quit"]:
                break

            if not question:
                continue

            try:

                answer = await agent.ask(question)

                print("\n" + "=" * 60)
                print("ANSWER")
                print("=" * 60)

                print(answer)

            except Exception as error:

                print(f"\nError: {error}")

    finally:

        await agent.close()


if __name__ == "__main__":

    asyncio.run(main())


    