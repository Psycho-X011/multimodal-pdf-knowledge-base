import json
from pathlib import Path
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))
from processing.table_processor import TableProcessor
from intelligence.table_analyzer import TableAnalyzer
from processing.table_serializer import TableSerializer


processor = TableProcessor()
analyzer = TableAnalyzer()
serializer = TableSerializer()

document_dir = Path(
    "data/processed/pdf/Key_Business_Analytics_The_60+_Tools_Every_Manager_Needs_to_Turn"
)

with open(
    document_dir / "middle_json.json",
    "r",
    encoding="utf-8"
) as file:

    data = json.load(file)


output_dir = document_dir / "tables"

table_index = 0

for page in data["pages"]:

    for block in page.get("blocks", []):

        if block.get("type") != "table":
            continue

        for item in block.get("content", []):

            table = processor.process_table(
                item.get("content", "")
            )

            analysis = analyzer.analyze(table)

            serialized = serializer.serialize(
                table=table,
                analysis=analysis,
                page_number=page.get("page_idx"),
                table_index=table_index,
                source=document_dir.name
            )

            output_path = (
                output_dir / f"table_{table_index}.json"
            )

            serializer.save(
                serialized,
                output_path
            )

            print("Saved:", output_path)

            table_index += 1

print("\nTotal tables saved:", table_index)