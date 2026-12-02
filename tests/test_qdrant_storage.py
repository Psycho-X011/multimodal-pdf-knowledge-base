import json
import sys
import tempfile
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from vector_store.qdrant_manager import QdrantManager


EMBEDDED_FILE = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "pdf"
    / "Key_Business_Analytics_The_60+_Tools_Every_Manager_Needs_to_Turn"
    / "embedded_chunks.json"
)


def main():

    if not EMBEDDED_FILE.exists():
        raise FileNotFoundError(EMBEDDED_FILE)

    print("\nLoading embedded chunks...")

    with EMBEDDED_FILE.open("r", encoding="utf-8") as file:
        data = json.load(file)

    chunks = data["chunks"]

    if not chunks:
        raise ValueError("No embedded chunks found.")

    embeddings = [
        chunk["embedding"]
        for chunk in chunks
    ]

    vector_size = len(embeddings[0])

    payload_chunks = []

    for chunk in chunks:

        payload = dict(chunk)
        payload.pop("embedding", None)

        payload_chunks.append(payload)

    print("Chunks loaded:", len(chunks))
    print("Embedding dimension:", vector_size)

    with tempfile.TemporaryDirectory() as temp_dir:

        manager = QdrantManager(
            storage_path=Path(temp_dir) / "vector_db",
            collection_name="storage_test",
            vector_size=vector_size
        )

        try:

            print("\nUploading vectors to temporary Qdrant...")

            uploaded = manager.upsert_chunks(
                chunks=payload_chunks,
                embeddings=embeddings
            )

            stored = manager.count()

            print("\n" + "=" * 50)
            print("QDRANT STORAGE TEST COMPLETED")
            print("=" * 50)

            print("Uploaded chunks:", uploaded)
            print("Stored points:", stored)

            assert uploaded == len(chunks)
            assert stored == len(chunks)

        finally:
            manager.close()


if __name__ == "__main__":
    main()