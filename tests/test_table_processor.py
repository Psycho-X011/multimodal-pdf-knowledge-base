import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from processing.table_processor import TableProcessor


processor = TableProcessor()

document_dir = Path(
    "data/processed/pdf/Key_Business_Analytics_The_60+_Tools_Every_Manager_Needs_to_Turn"
)

json_path = document_dir / "middle_json.json"

with open(json_path, "r", encoding="utf-8") as file:
    data = json.load(file)


for page in data["pages"]:

    for block in page.get("blocks", []):

        if block.get("type") != "table":
            continue

        content_items = block.get("content", [])

        for item in content_items:

            html = item.get("content", "")

            result = processor.process_table(html)

            print("\n" + "=" * 60)
            print("PAGE:", page.get("page_idx"))
            print("ROWS:", result["row_count"])
            print("COLUMNS:", result["column_count"])

            print("\nHEADER CANDIDATES:")
            print(result["header_candidates"])

            print("\nMATRIX:")

            for row in result["matrix"]:

                print([
                    cell["text"]
                    for cell in row
                ])