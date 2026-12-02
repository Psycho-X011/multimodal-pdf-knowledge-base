import json
from pathlib import Path
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))
from processing.table_processor import TableProcessor
from intelligence.table_analyzer import TableAnalyzer


processor = TableProcessor()
analyzer = TableAnalyzer()

document_dir = Path(
    "data/processed/pdf/Key_Business_Analytics_The_60+_Tools_Every_Manager_Needs_to_Turn"
)

with open(document_dir / "middle_json.json", "r", encoding="utf-8") as file:
    data = json.load(file)


for page in data["pages"]:

    for block in page.get("blocks", []):

        if block.get("type") != "table":
            continue

        for item in block.get("content", []):

            table = processor.process_table(
                item.get("content", "")
            )

            analysis = analyzer.analyze(table)

            print("\n" + "=" * 60)
            print("PAGE:", page.get("page_idx"))
            print("HEADERS:", analysis["headers"])
            print("ROW TYPES:", analysis["row_types"])
            print("DATA ROWS:", len(analysis["data_rows"]))