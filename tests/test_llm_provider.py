import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from llm.llm_factory import create_llm_provider


def main():

    llm = create_llm_provider()

    try:
        response = llm.generate(
            "Explain what a PDF document is in two sentences."
        )

        print("\nLLM RESPONSE")
        print("=" * 50)
        print(response)

    finally:
        llm.close()


if __name__ == "__main__":
    main()