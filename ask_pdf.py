from llm.rag_pipeline import RAGPipeline


def main():

    rag = RAGPipeline(top_k=5)

    print("\nPDF Question Answering System")
    print("Type 'exit' to quit.")

    try:

        while True:

            question = input("\nYour question: ").strip()

            if question.lower() == "exit":
                break

            try:

                result = rag.ask(question)

                print("\n" + "=" * 60)
                print("ANSWER")
                print("=" * 60)

                print(result["answer"])

                print("\nSOURCES")

                for source in result["sources"]:
                    print(source)

            except Exception as error:
                print(f"Error: {error}")

    finally:
        rag.close()


if __name__ == "__main__":
    main()