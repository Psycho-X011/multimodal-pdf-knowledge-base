from pathlib import Path
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))
from extraction.chart_extractor import ChartExtractor

document_dir = Path(
    "data/processed/pdf/"
    "Key_Business_Analytics_The_60+_Tools_Every_Manager_Needs_to_Turn"
)

extractor = ChartExtractor()

charts = extractor.extract(
    document_dir=document_dir,
    source_name=document_dir.name
)

print("\nCHART EXTRACTION SUMMARY")
print("=" * 50)

print("Total charts:", len(charts))

for chart in charts:

    print("\nChart:", chart["chart_index"])
    print("Page:", chart["page"])

    print("Images:", chart["image_paths"])

    print("Text:")
    for item in chart["text"]:
        print("-", item)

    print("Footnotes:")
    for item in chart["footnotes"]:
        print("-", item)