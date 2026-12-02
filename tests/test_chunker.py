import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from processing.chunker import ContentChunker


def main():

    chunker = ContentChunker(
        chunk_size=1800,
        chunk_overlap=200
    )

    input_path = (
        PROJECT_ROOT
        / "data"
        / "processed"
        / "pdf"
        / "file-example_PDF_500_kB"
        / "structured_content.json"
    )

    result = chunker.process(
        input_path=str(input_path)
    )

    print("\nCHUNKER TEST COMPLETED")
    print(result)


if __name__ == "__main__":
    main()