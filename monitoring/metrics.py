from __future__ import annotations

import json
from collections import Counter
from pathlib import Path


def collect_document_metrics(processed_root="data/processed/pdf"):
    root = Path(processed_root)
    report = Counter()
    documents = 0
    for chunks_path in root.glob("*/chunks.json"):
        documents += 1
        data = json.loads(chunks_path.read_text(encoding="utf-8"))
        for chunk in data.get("chunks", []):
            report[f"chunks_{chunk.get('content_type', 'unknown')}"] += 1
        report["chunks_total"] += len(data.get("chunks", []))
    report["documents"] = documents
    return dict(report)
