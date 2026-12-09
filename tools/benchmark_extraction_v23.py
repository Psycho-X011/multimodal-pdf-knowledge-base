"""Run V2.3 extraction modes into the isolated extraction staging area.

This command never calls the production processor or vector store.  It records
the original-PDF reconciliation, hybrid conflicts, and the chunks produced
from the reconciled ``pages`` representation.
"""

from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from extraction.extraction_router import ExtractionRouter
from extraction.extraction_validator import compare_extractions
from processing.chunker import ContentChunker


def parse_pages(value: str) -> tuple[int, int]:
    start, end = (int(part) for part in value.split("-", 1))
    if start < 1 or end < start:
        raise ValueError("pages must be a one-based inclusive range")
    return start, end


def chunk_count(document: dict, staging: Path) -> int:
    target = staging / "reconciled.json"
    target.write_text(json.dumps(document, ensure_ascii=False), encoding="utf-8")
    result = ContentChunker(chunk_size=500).process(target)
    return int(result["total_chunks"])


def run(pdf: Path, staging: Path, pages: tuple[int, int]) -> dict:
    staging.mkdir(parents=True, exist_ok=True)
    router = ExtractionRouter(processed_root=staging / "mineru")
    outputs = {}
    for mode in ("mineru", "docling", "hybrid", "auto"):
        result = router.extract(pdf, mode=mode, page_range=pages,
                                docling_options={"do_ocr": True,
                                                 "do_table_structure": True,
                                                 "enrich_formulas": True})
        mode_dir = staging / mode
        mode_dir.mkdir(parents=True, exist_ok=True)
        (mode_dir / "normalized.json").write_text(
            json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
        outputs[mode] = {
            "blocks": len(result.get("blocks", [])),
            "pages": sorted({int(item.get("page", 1)) for item in result.get("blocks", [])}),
            "blocks_by_type": {kind: sum(item.get("type") == kind for item in result.get("blocks", []))
                               for kind in sorted({item.get("type") for item in result.get("blocks", [])})},
            "chunk_count": chunk_count(result, mode_dir),
            "metadata": result.get("metadata", {}),
        }
    outputs["comparison"] = compare_extractions(
        json.loads((staging / "mineru" / "normalized.json").read_text()),
        json.loads((staging / "docling" / "normalized.json").read_text()),
    )
    report = {"schema_version": "extraction-benchmark-v23",
              "generated_at": datetime.now(timezone.utc).isoformat(),
              "source": str(pdf), "page_range": list(pages), "modes": outputs}
    (staging / "extraction_benchmark_v23.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    return report


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("pdf", type=Path)
    parser.add_argument("--pages", type=parse_pages, default=(1, 7))
    parser.add_argument("--staging", type=Path,
                        default=ROOT / "data/staging_v23_extraction")
    args = parser.parse_args()
    report = run(args.pdf.resolve(), args.staging.resolve(), args.pages)
    print(json.dumps({mode: value.get("blocks") for mode, value in report["modes"].items()
                      if mode != "comparison"}, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
