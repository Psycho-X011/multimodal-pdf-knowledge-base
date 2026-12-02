import sys
import tempfile
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from vector_store.qdrant_manager import QdrantManager


def main():

    print("\nQDRANT DELETE TEST")
    print("=" * 50)

    chunks = [
        {
            "chunk_id": "test-document-a-001",
            "content": "First test document.",
            "metadata": {
                "document": "test_document_a"
            }
        },
        {
            "chunk_id": "test-document-a-002",
            "content": "Second test document.",
            "metadata": {
                "document": "test_document_a"
            }
        },
        {
            "chunk_id": "test-document-b-001",
            "content": "Another test document.",
            "metadata": {
                "document": "test_document_b"
            }
        }
    ]

    embeddings = [
        [1.0, 0.0, 0.0, 0.0],
        [0.0, 1.0, 0.0, 0.0],
        [0.0, 0.0, 1.0, 0.0]
    ]

    with tempfile.TemporaryDirectory() as temp_dir:

        manager = QdrantManager(
            storage_path=Path(temp_dir) / "vector_db",
            collection_name="delete_test",
            vector_size=4
        )

        try:

            manager.upsert_chunks(
                chunks=chunks,
                embeddings=embeddings
            )

            before = manager.count()

            print("Vectors before deletion:", before)

            assert before == 3

            deleted = manager.delete_document(
                "test_document_a"
            )

            after = manager.count()

            print("\nVectors deleted:", deleted)
            print("Vectors after deletion:", after)

            assert deleted == 2
            assert after == 1

            assert manager.count_document(
                "test_document_a"
            ) == 0

            assert manager.count_document(
                "test_document_b"
            ) == 1

            print("\nDELETE TEST PASSED")

        finally:
            manager.close()


if __name__ == "__main__":
    main()