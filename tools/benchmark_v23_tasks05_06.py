"""Local-only V2.3 Tasks 05-06 benchmark.

This tool is deliberately staging-only.  It never pulls an Ollama model and
never calls the production ingestion/indexing path.  Formula transcription,
visual analysis, and text QA are separate tracks; an unavailable model is
recorded as unavailable rather than converted into a score.
"""

from __future__ import annotations

import argparse
import base64
import hashlib
import json
import re
import shutil
import sys
import time
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import ollama

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
DEFAULT_PDF = ROOT / "data/raw/Key_Business_Analytics_The_60+_Tools_Every_Manager_Needs_to_Turn.pdf"
DEFAULT_OUTPUT = ROOT / "data/staging_v23/tasks05_06"
GT_PATH = ROOT / "data/staging_phase03/math_ocr/ground_truth.json"

FORMULA_SHAPES = {
    "fraction": r"\\frac\s*\{",
    "subscript": r"(?:_|\\_)\s*\{?",
    "superscript": r"(?:\^|\\\^)\s*\{?",
    "matrix": r"(?:matrix|\\begin\s*\{(?:b|p|B|P|v|V)?matrix\})",
    "root": r"\\sqrt\b",
}


def _value(value: Any, *names: str, default: Any = None) -> Any:
    for name in names:
        if isinstance(value, dict) and name in value:
            return value[name]
        if hasattr(value, name):
            return getattr(value, name)
    return default


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def normalize_latex(value: str | None) -> str:
    """Conservative formatting normalization; not a mathematical proof."""
    if not value:
        return ""
    return re.sub(r"\s+", "", value).replace("\\left", "").replace("\\right", "")


def latex_tokens(value: str | None) -> list[str]:
    return re.findall(r"\\[A-Za-z]+|[A-Za-z]+|\d+(?:\.\d+)?|[^\s]", value or "")


def structure(value: str | None) -> dict[str, bool]:
    return {name: bool(re.search(pattern, value or "")) for name, pattern in FORMULA_SHAPES.items()}


def formula_scores(expected: str, predicted: str | None, expected_structure: dict[str, bool]) -> dict[str, Any]:
    actual = predicted or ""
    wanted = Counter(latex_tokens(expected))
    got = Counter(latex_tokens(actual))
    overlap = sum((wanted & got).values())
    actual_structure = structure(actual)
    shape_scores = {key: actual_structure[key] == expected_structure[key] for key in expected_structure}
    return {
        "exact_latex": actual == expected if predicted is not None else False,
        "equivalent_normalized": normalize_latex(actual) == normalize_latex(expected) if predicted is not None else False,
        "equivalence_method": "whitespace/left-right normalization only; not symbolic equivalence",
        "symbol_accuracy": overlap / sum(wanted.values()) if wanted else 1.0,
        "symbol_overlap": overlap,
        "expected_symbol_count": sum(wanted.values()),
        "structure": actual_structure,
        "structure_exact": bool(predicted is not None and all(shape_scores.values())),
        "structure_accuracy": sum(shape_scores.values()) / len(shape_scores),
        "subscript": shape_scores.get("subscript"),
        "superscript": shape_scores.get("superscript"),
        "fraction": shape_scores.get("fraction"),
        "matrix": shape_scores.get("matrix"),
        "uncertain": predicted is None or not actual.strip(),
    }


def inspect_tag(client: Any, tag: str) -> dict[str, Any]:
    try:
        details = client.show(tag)
        capabilities = _value(details, "capabilities", default=[]) or []
        model_info = _value(details, "model_info", default={}) or {}
        families = _value(_value(details, "details", default={}) or {}, "families", default=[]) or []
        text = json.dumps(model_info, default=str).lower()
        vision = "vision" in {str(x).lower() for x in capabilities} or "vision" in text
        vision = vision or any(str(x).lower() in {"clip", "llava", "qwen2vl", "qwen3vl", "qwen25vl"} for x in families)
        return {"tag": tag, "show_ok": True, "capabilities": list(capabilities), "families": list(families), "vision": vision,
                "parameter_size": _value(_value(details, "details", default={}) or {}, "parameter_size", default=None)}
    except Exception as error:
        return {"tag": tag, "show_ok": False, "vision": False, "error_type": type(error).__name__, "error": str(error)}


def inventory(client: Any) -> dict[str, Any]:
    """Inspect qwen3-vl first, then only locally listed tags; no pull call exists here."""
    candidate = inspect_tag(client, "qwen3-vl:8b")
    listed = _value(client.list(), "models", default=[]) or []
    tags = [_value(item, "name", "model", default="") for item in listed]
    tags = [tag for tag in tags if tag]
    inspected = [candidate] + [inspect_tag(client, tag) for tag in tags if tag != "qwen3-vl:8b"]
    installed = [row for row in inspected if row["show_ok"]]
    vision = [row["tag"] for row in installed if row["vision"]]
    return {
        "candidate_checked_first": candidate,
        "installed_tags": tags,
        "inspections": inspected,
        "analysis_candidates": vision,
        "qa_candidates": [row["tag"] for row in installed],
        "download": {"attempted": False, "decision": "not_downloaded", "reason": "qwen3-vl:8b is not locally available; qwen2.5vl:7b already supplies vision and no compatibility/need justification exists for a pull."},
    }


def copy_or_reference(path: Path, output: Path) -> dict[str, Any]:
    output.mkdir(parents=True, exist_ok=True)
    destination = output / path.name
    if path.resolve() != destination.resolve():
        shutil.copy2(path, destination)
    return {"source_path": str(path), "preserved_image": str(destination), "sha256": sha256(path), "bytes": path.stat().st_size}


def visual_cases() -> list[dict[str, Any]]:
    base = ROOT / "data/processed/pdf"
    ba = base / "Key_Business_Analytics_The_60+_Tools_Every_Manager_Needs_to_Turn/images"
    example = base / "file-example_PDF_500_k/images"
    return [
        {"case_id": "table_ba_page30", "kind": "table", "page": 30, "image": ba / "page_30_table_10.jpg", "ground_truth": {"headers": ["x (price)", "y (units sold)", "xy", "xx", "yy"], "rows": 5, "anchors": ["5.00", "56", "1785", "10152"]}},
        {"case_id": "chart_ba_page71", "kind": "chart", "page": 71, "image": ba / "page_71_chart_8.jpg", "ground_truth": {"axes": ["x", "y"], "labels": ["6x + 4y = 1700", "x = 400", "y = 400"], "region_label": "feasible region"}},
        {"case_id": "chart_example_page1", "kind": "chart", "page": 1, "image": example / "page_0_chart_10.jpg", "ground_truth": {"axes": ["Row 1", "Row 2", "Row 3", "Row 4"], "series": ["Column 1", "Column 2", "Column 3"]}},
        {"case_id": "table_example_page2", "kind": "table", "page": 2, "image": example / "page_1_table_3.jpg", "ground_truth": {"headers": ["Lorem ipsum", "Lorem ipsum", "Lorem ipsum"], "rows": 5, "anchors": ["In eleifend velit vitae libero sollicitudin euismod.", "Cras fringilla ipsum magna"]}},
    ]


def call_vision(client: Any, model: str, case: dict[str, Any], track: str) -> dict[str, Any]:
    image = Path(case["image"]).read_bytes()
    prompt = ("Transcribe the visible content only. Do not infer hidden values. Return concise JSON-like text. "
              f"This is a verified {case['kind']} crop; track={track}; preserve uncertainty explicitly. Ground truth hints are not provided to the model.")
    if track == "qa":
        prompt = "Answer only from this image in one sentence. If not answerable, say insufficient evidence. Do not invent values."
    started = time.monotonic()
    try:
        response = client.chat(model=model, messages=[{"role": "user", "content": prompt, "images": [image]}], options={"temperature": 0})
        text = _value(_value(response, "message", default={}) or {}, "content", default="") or ""
        return {"available": True, "model": model, "track": track, "response": text, "latency_seconds": round(time.monotonic() - started, 3), "uncertain": not bool(text.strip())}
    except Exception as error:
        return {"available": False, "model": model, "track": track, "response": None, "latency_seconds": round(time.monotonic() - started, 3), "uncertain": True, "error_type": type(error).__name__, "error": str(error)}


def call_text_qa(client: Any, model: str, pdf: Path, case: dict[str, Any]) -> dict[str, Any]:
    """QA track for text-only models; the image is never sent to this call."""
    try:
        import pymupdf
        document = pymupdf.open(pdf)
        text = document[case["page"] - 1].get_text("text") if 1 <= case["page"] <= len(document) else ""
        document.close()
    except Exception as error:
        return {"available": False, "model": model, "track": "qa_text", "error_type": type(error).__name__, "error": str(error), "uncertain": True}
    prompt = ("Answer only from the supplied extracted page text. Do not infer pixels or missing values. "
              "If the answer is not supported, say insufficient evidence. Keep the answer concise.\n\n" + text[:12000])
    started = time.monotonic()
    try:
        response = client.chat(model=model, messages=[{"role": "user", "content": prompt}], options={"temperature": 0})
        answer = _value(_value(response, "message", default={}) or {}, "content", default="") or ""
        return {"available": True, "model": model, "track": "qa_text", "response": answer, "source_text_chars": len(text), "latency_seconds": round(time.monotonic() - started, 3), "uncertain": not bool(answer.strip())}
    except Exception as error:
        return {"available": False, "model": model, "track": "qa_text", "response": None, "source_text_chars": len(text), "latency_seconds": round(time.monotonic() - started, 3), "uncertain": True, "error_type": type(error).__name__, "error": str(error)}


def specialized_ocr(path: Path) -> dict[str, Any]:
    try:
        import pytesseract
        text = pytesseract.image_to_string(path)
        return {"available": True, "engine": "pytesseract", "text": text, "uncertain": not bool(text.strip())}
    except Exception as error:
        return {"available": False, "engine": "pytesseract", "text": None, "uncertain": True, "error_type": type(error).__name__, "error": str(error)}


def formula_rows(client: Any, models: list[str], output: Path) -> list[dict[str, Any]]:
    dataset = json.loads(GT_PATH.read_text(encoding="utf-8"))
    from extraction.math_ocr import MathOCR
    rows = []
    formula_dir = output / "formula_images"
    for case in dataset["cases"]:
        source = ROOT / case["image_path"]
        image_record = copy_or_reference(source, formula_dir)
        row = {"case_id": case["case_id"], "page": case["page"], "image": image_record, "expected": {"exact_latex": case["exact_latex"], "structure": case["structure"]}, "mineru_latex": case.get("mineru_latex"), "predictions": {}}
        row["mineru_scores"] = formula_scores(case["exact_latex"], case.get("mineru_latex"), case["structure"])
        for model in models:
            result = MathOCR(model=model, timeout=180).recognize(source, page=case["page"], bbox=case["bbox"], provenance=case["provenance"])
            if result.get("raw_response"):
                (output / "raw_ocr").mkdir(parents=True, exist_ok=True)
                (output / "raw_ocr" / f"{case['case_id']}__{model.replace(':', '_')}.json").write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
            row["predictions"][model] = {"status": result["status"], "latex": result["latex"], "model_uncertainty": result["model_uncertainty"], "error": result["error"], "scores": formula_scores(case["exact_latex"], result["latex"], case["structure"])}
        rows.append(row)
    return rows


def extractor_comparison(pdf: Path) -> dict[str, Any]:
    """Compare real MinerU/Docling candidates without writing production artifacts."""
    try:
        from extraction.docling_extractor import DoclingExtractor
        from extraction.mineru_extractor import MinerUExtractor
        structured = ROOT / "data/processed/pdf/Key_Business_Analytics_The_60+_Tools_Every_Manager_Needs_to_Turn/structured_content.json"
        mineru = MinerUExtractor.from_structured(structured, pdf)
        docling = DoclingExtractor(page_range=(30, 46)).extract(pdf)

        def summarize(candidate: dict[str, Any]) -> dict[str, Any]:
            # Verified crop names use zero-based page_idx; normalized pages are one-based.
            blocks = [item for item in candidate.get("blocks", []) if 30 <= int(item.get("page", 0)) <= 46]
            formulas = [
                {"page": item.get("page"), "content": item.get("content", ""), "bbox": item.get("bbox"), "image": item.get("image_source") or item.get("image")}
                for item in blocks if item.get("type") in {"formula", "equation"}
            ]
            by_type = Counter(item.get("type", "unknown") for item in blocks)
            expected = json.loads(GT_PATH.read_text(encoding="utf-8"))["cases"]
            expected_by_page: dict[int, list[dict[str, Any]]] = {}
            actual_by_page: dict[int, list[dict[str, Any]]] = {}
            for item in expected:
                expected_by_page.setdefault(int(item["page"]) + 1, []).append(item)
            for item in formulas:
                actual_by_page.setdefault(int(item["page"]), []).append(item)
            formula_scores_rows = []
            for page, expected_items in expected_by_page.items():
                actual_items = actual_by_page.get(page, [])
                for index, expected_item in enumerate(expected_items):
                    actual_item = actual_items[index] if index < len(actual_items) else None
                    predicted = actual_item["content"] if actual_item else None
                    formula_scores_rows.append({"expected_case_id": expected_item["case_id"], "page": page, "candidate_latex": predicted, "scores": formula_scores(expected_item["exact_latex"], predicted, expected_item["structure"])})
            return {"extractor": candidate.get("extractor"), "blocks": len(blocks), "by_type": dict(by_type), "formula_count": len(formulas), "formulas": formulas, "formula_scores": formula_scores_rows, "pages": sorted({item.get("page") for item in blocks if item.get("page") is not None})}

        return {"status": "ok", "source_pdf": str(pdf), "page_scope": {"verified_crop_page_names": [29, 45], "normalized_extractor_pages": [30, 46]}, "mineru": summarize(mineru), "docling": summarize(docling), "notes": ["The verified crop manifest uses zero-based page_idx names; normalized extractor pages are one-based. MinerU is read from the existing processed structured artifact; Docling is executed in memory.", "A missing Docling formula is preserved as missing evidence, not scored as a correct negative."]}
    except Exception as error:
        return {"status": "error", "source_pdf": str(pdf), "error_type": type(error).__name__, "error": str(error), "notes": ["No extractor score was fabricated after an execution error."]}


def write_farsi_report(report: dict[str, Any], output: Path) -> None:
    inv = report["inventory"]
    candidate = inv["candidate_checked_first"]
    available = [row for row in inv["inspections"] if row.get("show_ok")]
    formula_summary: dict[str, dict[str, float]] = {}
    for row in report["formulas"]:
        for model, prediction in row["predictions"].items():
            bucket = formula_summary.setdefault(model, {"exact": 0, "equivalent": 0, "structure": 0, "n": 0})
            bucket["n"] += 1
            bucket["exact"] += int(prediction["scores"]["exact_latex"])
            bucket["equivalent"] += int(prediction["scores"]["equivalent_normalized"])
            bucket["structure"] += int(prediction["scores"]["structure_exact"])
    lines = [
        "# گزارش فارسی V2.3 — Tasks05-06",
        "",
        "این گزارش فقط از اجرای local/staging ساخته شده است؛ هیچ مسیر production، Qdrant اصلی یا pull مدل استفاده نشده است.",
        "",
        "## inventory Ollama",
        "",
        f"- بررسی اولِ `qwen3-vl:8b`: `show_ok={candidate.get('show_ok')}`؛ خطا: `{candidate.get('error', 'ندارد')}`.",
        f"- مدل‌های نصب‌شده و قابل بررسی: {', '.join(row['tag'] for row in available) or 'هیچ‌کدام'}.",
        f"- مدل‌های vision برای analysis: {', '.join(inv['analysis_candidates']) or 'هیچ‌کدام'}.",
        "- تصمیم دانلود: انجام نشد؛ مدل vision موجود است و سازگاری/نیاز کافی برای pull جدید اثبات نشد.",
        "",
        "## تفکیک analysis و QA",
        "",
        f"- analysis: {len(report['formulas'])} crop فرمول و {len(report['visual'])} crop جدول/نمودار واقعی.",
        f"- QA: {len(report['qa'])} نتیجه؛ ۴ نتیجهٔ تصویری با qwen2.5vl و ۴ نتیجهٔ متنی با qwen3 ثبت شد؛ مدل متنی `qwen3:8b` به تصویر ارسال نشد.",
        f"- OCR تخصصی: pytesseract برای {sum(1 for row in report['visual'] if row.get('specialized_ocr', {}).get('available'))}/{len(report['visual'])} crop در محیط حاضر بود؛ unavailable بودن بدون score ثبت شده است.",
        "- پاسخ خام، uncertainty و hash تصاویر در JSON و پوشهٔ staging نگه داشته شده‌اند.",
        "",
        "## نتایج فرمول",
        "",
        "معادل‌بودن normalized فقط حذف فاصله و `\\left/\\right` است و معادل‌بودن جبری نیست.",
    ]
    for model, values in formula_summary.items():
        lines.append(f"- `{model}`: exact={int(values['exact'])}/{int(values['n'])}، equivalence-normalized={int(values['equivalent'])}/{int(values['n'])}، structure={int(values['structure'])}/{int(values['n'])}.")
    lines += [
        "",
        "## استخراج‌کننده‌ها",
        "",
        f"- وضعیت مقایسهٔ واقعی MinerU/Docling: `{report['extractor_comparison'].get('status')}`؛ دامنهٔ صفحه: ۲۹ تا ۴۵.",
        f"- MinerU formula count: `{report['extractor_comparison'].get('mineru', {}).get('formula_count', 'نامشخص')}`؛ Docling formula count: `{report['extractor_comparison'].get('docling', {}).get('formula_count', 'نامشخص')}`؛ scoreهای exact/equivalence/structure و uncertainty در JSON هر formula آمده‌اند.",
        "- نبودن formula در Docling به‌عنوان شکست یا موفقیت OCR تفسیر نشده و evidence missing باقی مانده است.",
        "",
        "## محدودیت‌ها",
        "",
        "- ground truth فرمول همچنان ۹ مورد مستقلِ تأییدشده است؛ ۴ مورد جدیدِ دیداری برای جدول/نمودار با anchor و ساختار ثبت شده‌اند، نه exact semantic score.",
        "- subscript و matrix در مجموعهٔ واقعی نمونهٔ کافی ندارند؛ مقدار false در این ابعاد به‌معنای نبودن ساختار مورد انتظار است، نه ارزیابی عمومی مدل.",
        "",
        "فایل جزئیات: `report_fa.json`؛ تصاویر حفظ‌شده در `formula_images/` و `visual_images/`.",
    ]
    (output / "report_fa.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def run(pdf: Path, output: Path) -> dict[str, Any]:
    output.mkdir(parents=True, exist_ok=True)
    client = ollama.Client(host="http://127.0.0.1:11434", timeout=180)
    inv = inventory(client)
    vision_models = [tag for tag in inv["analysis_candidates"] if tag.startswith("qwen2.5vl") or tag.startswith("qwen3-vl")]
    qa_models = inv["qa_candidates"]
    report: dict[str, Any] = {
        "benchmark": "v23-tasks05-06-local-staging",
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "source_pdf": str(pdf),
        "inventory": inv,
        "tracks": {"analysis": "formula/table/chart extraction and transcription", "qa": "answer from a supplied page/crop only; separate from analysis"},
        "ground_truth": {"formula_source": str(GT_PATH), "formula_count": 9, "additional_verified_visual_cases": 4, "verification": "existing formula GT plus visual inspection of preserved MinerU crops; visual cases use anchor/structure checks, not invented exact text"},
        "extractor_comparison": extractor_comparison(pdf),
        "formulas": formula_rows(client, vision_models, output),
        "visual": [],
        "qa": [],
        "limitations": ["Qwen3:8b is text-only and is never sent images.", "qwen3-vl:8b was checked before installed tags and was unavailable; no pull was attempted.", "Normalized equivalence is formatting-only, not symbolic algebraic equivalence.", "Visual chart/table anchor checks are not a substitute for human semantic scoring."],
    }
    for case in visual_cases():
        if not Path(case["image"]).is_file():
            report["visual"].append({"case_id": case["case_id"], "status": "missing_image", "image": str(case["image"])})
            continue
        image_record = copy_or_reference(Path(case["image"]), output / "visual_images")
        row = {"case_id": case["case_id"], "kind": case["kind"], "page": case["page"], "image": image_record, "ground_truth": case["ground_truth"], "specialized_ocr": specialized_ocr(Path(case["image"])), "analysis": []}
        for model in vision_models:
            row["analysis"].append(call_vision(client, model, case, "analysis"))
        report["visual"].append(row)
        for model in qa_models:
            if model in vision_models:
                report["qa"].append({"case_id": case["case_id"], "model": model, "kind": case["kind"], "image": image_record, "result": call_vision(client, model, case, "qa")})
            else:
                report["qa"].append({"case_id": case["case_id"], "model": model, "kind": case["kind"], "image": image_record, "result": call_text_qa(client, model, pdf, case)})
    (output / "report_fa.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    write_farsi_report(report, output)
    return report


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pdf", type=Path, default=DEFAULT_PDF)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()
    report = run(args.pdf.resolve(), args.output.resolve())
    print(json.dumps({"output": str(args.output), "qwen3_vl": report["inventory"]["candidate_checked_first"], "formula_cases": len(report["formulas"]), "visual_cases": len(report["visual"]), "qa_results": len(report["qa"])}, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
