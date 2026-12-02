import ollama
from pathlib import Path
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))
image_path = Path(
    "data/processed/pdf/"
    "Key_Business_Analytics_The_60+_Tools_Every_Manager_Needs_to_Turn/"
    "images/page_72_chart_0.jpg"
)

response = ollama.chat(
    model="qwen2.5vl:7b",
    messages=[
        {
            "role": "user",
            "content": """
            Analyze this chart carefully.

            Identify:
            1. Chart type
            2. Chart title
            3. X-axis and Y-axis
            4. Important values and data points
            5. Relationships between variables
            6. Main conclusion of the chart

            Do not guess missing information.
            """,
            "images": [str(image_path)]
        }
    ]
)

print(response["message"]["content"])