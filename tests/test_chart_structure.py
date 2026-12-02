import json
from pathlib import Path
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))
document_dir = Path(
    "data/processed/pdf/"
    "Key_Business_Analytics_The_60+_Tools_Every_Manager_Needs_to_Turn"
)

json_path = document_dir / "middle_json.json"

with open(json_path, "r", encoding="utf-8") as file:
    data = json.load(file)

for page in data.get("pages", []):

    for block in page.get("blocks", []):

        if block.get("type") in {"chart", "chart_body"}:

            print("\n" + "=" * 70)
            print("PAGE:", page.get("page_idx"))
            print("BLOCK TYPE:", block.get("type"))
            print("=" * 70)

            print(
                json.dumps(
                    block,
                    ensure_ascii=False,
                    indent=4
                )
            )