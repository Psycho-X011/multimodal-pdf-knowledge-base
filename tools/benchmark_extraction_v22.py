"""Benchmark local MinerU and Docling extraction on selected PDF pages.

The benchmark writes only to ``data/staging_task02`` by default.  It never
calls the production pipeline, writes processed artifacts, or opens Qdrant.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from datetime import datetime, timezone
from pathlib import Path

import pdfplumber
import pymupdf

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from extraction.docling_extractor import DoclingExtractor
from extraction.extraction_validator import compare_extractions
from extraction.mineru_extractor import MinerUExtractor


def parse_page_range(value: str) -> tuple[int, int]:
    try:
        start, end = (int(part) for part in value.split("-", 1))
    except (TypeError, ValueError) as error:
        raise argparse.ArgumentTypeError("page range must look like 2-7") from error
    if start < 1 or end < start:
        raise argparse.ArgumentTypeError("page range must be one-based and inclusive")
    return start, end


def inspect_pdf(pdf_path: Path, page_range: tuple[int, int]) -> dict:
    start, end = page_range
    pages = []
    document = pymupdf.open(pdf_path)
    try:
        if end > len(document):
            raise ValueError(f"page range {page_range} exceeds {len(document)} PDF pages")
        for page_number in range(start, end + 1):
            page = document[page_number - 1]
            text = page.get_text("text") or ""
            pages.append({
                "page": page_number,
                "text_chars": len(text),
                "images": len(page.get_images(full=True)),
                "drawings": len(page.get_drawings()),
                "formula_markers": len(re.findall(r"(?:=|\\frac|\\sum|\\int|[∫∑√^])", text)),
                "formula_signal": [line.strip() for line in text.splitlines() if re.search(r"(?:=|\\frac|\\sum|\\int|[∫∑√^])", line)],
            })
    finally:
        document.close()

    with pdfplumber.open(pdf_path) as plumber:
        for row, page in zip(pages, plumber.pages[start - 1:end]):
            row["pdfplumber_chars"] = len(page.extract_text() or "")
            row["pdfplumber_tables"] = len(page.find_tables())
    return {"page_range": list(page_range), "pages": pages}


def run_benchmark(pdf_path: Path, output_root: Path, page_range: tuple[int, int]) -> dict:
    output_root.mkdir(parents=True, exist_ok=True)
    mineru_dir = output_root / "mineru"
    docling_dir = output_root / "docling"

    mineru_structured = mineru_dir / "structured_content.json"
    if mineru_structured.is_file():
        mineru = MinerUExtractor.from_structured(
            mineru_structured,
            pdf_path,
            source_pages=list(range(page_range[0], page_range[1] + 1)),
        )
    else:
        mineru = MinerUExtractor(
            output_dir=mineru_dir,
            page_range=page_range,
        ).extract(pdf_path)
    docling = DoclingExtractor(page_range=page_range).extract(pdf_path)

    # Keep the exported Docling representation inspectable without making it
    # part of the production schema.
    docling_export_path = docling_dir / "normalized.json"
    docling_export_path.parent.mkdir(parents=True, exist_ok=True)
    docling_export_path.write_text(json.dumps(docling, ensure_ascii=False, indent=2), encoding="utf-8")

    return {
        "schema_version": "extraction-benchmark-v22",
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "source": str(pdf_path),
        "inspection": inspect_pdf(pdf_path, page_range),
        "comparison": compare_extractions(mineru, docling),
        "candidates": {
            "mineru": mineru,
            "docling": docling,
        },
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("pdf", type=Path)
    parser.add_argument("--pages", type=parse_page_range, default=(2, 7))
    parser.add_argument(
        "--output",
        type=Path,
        default=PROJECT_ROOT / "data/staging_task02/extraction_benchmark_v22.json",
    )
    args = parser.parse_args()
    report = run_benchmark(args.pdf.resolve(), args.output.parent, args.pages)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    comparison = report["comparison"]
    print(json.dumps({
        "output": str(args.output),
        "mineru": comparison["first_coverage"],
        "docling": comparison["second_coverage"],
    }, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
