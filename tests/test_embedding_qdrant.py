import sys
import tempfile
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from intelligence.embedding_manager import EmbeddingManager
from vector_store.qdrant_manager import QdrantManager


PDF_NAME = "Key_Business_Analytics_The_60+_Tools_Every_Manager_Needs_to_Turn"

CHUNKS_PATH = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "pdf"
    / PDF_NAME
    / "chunks.json"
)


def main():

    if not CHUNKS_PATH.exists():
        raise FileNotFoundError(CHUNKS_PATH)

    print("\nLoading Embedding Manager...")

    embedding_manager = EmbeddingManager(
        model_name="BAAI/bge-m3",
        batch_size=16
    )

    print("\nProcessing PDF chunks...")

    data = embedding_manager.process_file(
        input_path=CHUNKS_PATH
    )

    chunks = data["chunks"]

    embeddings = [
        chunk.pop("embedding")
        for chunk in chunks
    ]

    print("\nCreating temporary Qdrant database...")

    with tempfile.TemporaryDirectory() as temp_dir:

        qdrant = QdrantManager(
            storage_path=Path(temp_dir) / "vector_db",
            collection_name="test_collection",
            vector_size=embedding_manager.dimension
        )

        try:

            print("\nUploading embeddings...")

            stored = qdrant.upsert_chunks(
                chunks=chunks,
                embeddings=embeddings
            )

            print("\n" + "=" * 50)
            print("EMBEDDING + QDRANT TEST COMPLETED")
            print("=" * 50)

            print("Document:", PDF_NAME)
            print("Total chunks:", len(chunks))
            print("Embedding dimension:", embedding_manager.dimension)
            print("Uploaded vectors:", stored)
            print("Stored points:", qdrant.count())

            assert stored == len(chunks)
            assert qdrant.count() == len(chunks)

        finally:
            qdrant.close()


if __name__ == "__main__":
    main()