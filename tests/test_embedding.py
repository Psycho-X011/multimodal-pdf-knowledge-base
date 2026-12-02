import sys
from pathlib import Path

# Add project root to Python path
PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from intelligence.embedding_manager import EmbeddingManager


input_path = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "pdf"
    / "Key_Business_Analytics_The_60+_Tools_Every_Manager_Needs_to_Turn"
    / "chunks.json"
)

manager = EmbeddingManager(
    model_name="BAAI/bge-m3",
    batch_size=16
)

manager.process_file(input_path)