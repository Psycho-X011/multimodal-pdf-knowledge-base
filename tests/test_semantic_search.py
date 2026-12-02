import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from intelligence.embedding_manager import EmbeddingManager
from vector_store.qdrant_manager import QdrantManager


def main():

    print("\nInitializing Embedding Model...")

    embedding_manager = EmbeddingManager(
        model_name="BAAI/bge-m3"
    )

    qdrant_manager = QdrantManager(
        storage_path=str(PROJECT_ROOT / "data" / "vector_db"),
        collection_name="pdf_knowledge_base",
        vector_size=1024
    )

    try:

        question = input("\nAsk something about your PDFs: ")

        if not question.strip():
            print("Question cannot be empty.")
            return

        print("\nGenerating query embedding...")

        query_embedding = embedding_manager.model.encode(
            question,
            normalize_embeddings=True,
            convert_to_numpy=True
        ).tolist()

        print("\nSearching Qdrant...")

        results = qdrant_manager.search(
            query_embedding=query_embedding,
            limit=5
        )

        print("\n" + "=" * 60)
        print("SEMANTIC SEARCH RESULTS")
        print("=" * 60)

        if not results:
            print("No relevant results found.")
            return

        for index, result in enumerate(results, start=1):

            payload = result["payload"]

            print(f"\nResult {index}")
            print("-" * 50)

            print(f"Score: {result['score']:.4f}")
            print(f"Content Type: {payload.get('content_type')}")
            print(f"Chunk ID: {payload.get('chunk_id')}")

            print("\nContent:")
            print(payload.get("content", "No content found."))

    finally:
        qdrant_manager.close()


if __name__ == "__main__":
    main()