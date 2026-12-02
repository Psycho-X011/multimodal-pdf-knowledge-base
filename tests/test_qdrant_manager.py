import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from vector_store.qdrant_manager import QdrantManager

def main():

    db = QdrantManager(
        storage_path=str(
            PROJECT_ROOT / "data" / "vector_db"
        ),
        collection_name="pdf_knowledge_base",
        vector_size=1024
    )

    try:

        print("\n" + "=" * 50)
        print("QDRANT DATABASE TEST")
        print("=" * 50)

        print("\nCollection information:")

        print(db.get_collection_info())

        print("\nTotal vectors:")

        print(db.count())

        documents = [
            "Key_Business_Analytics_The_60+_Tools_Every_Manager_Needs_to_Turn",
            "TA_Lecture_2,_Thermodynamics,_Energy_Engineering_&_Physics_Department (1)",
            "file-example_PDF_500_kB"
        ]

        print("\nDocument statistics:")

        for document in documents:

            count = db.count_document(document)

            print(f"{document}: {count} vectors")

        print("\nQDRANT TEST COMPLETED")

    finally:

        db.close()

if __name__ == "__main__":
    main()