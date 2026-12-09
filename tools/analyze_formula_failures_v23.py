"""Audit the v2.2 formula benchmark and create a leakage-safe v2.3 holdout.

This is deliberately an evidence audit, not a new retrieval experiment. It
joins each recorded case to the original PDF page, structured_content block,
and staged formula chunk before classifying the recorded top-five outcome.
No embedding scores or model assumptions are used.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
from collections import Counter
from pathlib import Path
from typing import Any, Iterable

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))
BENCHMARK_PATH = PROJECT_ROOT / "data/benchmarks/formula_benchmark_v22.json"
EVALUATION_PATH = PROJECT_ROOT / "data/staging_v21/evaluations/formula_evaluation_v22.json"
SOURCE_PATH = PROJECT_ROOT / "data/processed/pdf/Key_Business_Analytics_The_60+_Tools_Every_Manager_Needs_to_Turn/structured_content.json"
PDF_PATH = PROJECT_ROOT / "data/raw/Key_Business_Analytics_The_60+_Tools_Every_Manager_Needs_to_Turn.pdf"
STAGING_ROOTS = (PROJECT_ROOT / "data/staging_v21", PROJECT_ROOT / "data/staging_v22")
DOCUMENT = "Key_Business_Analytics_The_60+_Tools_Every_Manager_Needs_to_Turn"


def load_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def norm(value: str | None) -> str:
    return re.sub(r"\s+", " ", value or "").strip()


def digest(value: str) -> str:
    return hashlib.sha256(value.encode("utf-8")).hexdigest()


def source_equations(source: dict[str, Any]) -> list[dict[str, Any]]:
    return [block for page in source["pages"] for block in page.get("blocks", []) if block.get("type") == "equation"]


def _pdf_page_evidence(pdf_path: Path, page: int, formula_index: int) -> dict[str, Any]:
    """Verify page existence and a human-readable page anchor in the source PDF."""
    from pypdf import PdfReader

    reader = PdfReader(str(pdf_path))
    exists = 0 < page <= len(reader.pages)
    text = reader.pages[page - 1].extract_text() or "" if exists else ""
    anchors = {
        0: ("correlation",),
        1: ("correlation", "Practical example"), 2: ("correlation", "Practical example"),
        3: ("correlation", "Practical example"), 4: ("correlation", "Practical example"),
        5: ("correlation", "Practical example"), 6: ("correlation", "So:"),
        7: ("correlation", "-0.389"), 8: ("regression", "regression model"),
    }[formula_index]
    folded = text.casefold()
    present = [anchor for anchor in anchors if anchor.casefold() in folded]
    return {"pdf_page_exists": exists, "pdf_page_count": len(reader.pages),
            "pdf_anchor_candidates": list(anchors), "pdf_anchors_present": present,
            "pdf_page_anchor_verified": bool(present),
            "pdf_text_excerpt": re.sub(r"\s+", " ", text)[:500]}


def verify_ground_truth_v23(benchmark: dict[str, Any], source: dict[str, Any],
                            staging_roots: Iterable[Path], pdf_path: Path) -> dict[str, Any]:
    equations = source_equations(source)
    if len(equations) != len(benchmark["formulas"]):
        raise ValueError(f"Expected {len(benchmark['formulas'])} equations, found {len(equations)}")
    staged_by_root: dict[str, dict[int, dict[str, Any]]] = {}
    for root in staging_roots:
        chunks = load_json(root / "processed" / DOCUMENT / "chunks.json")["chunks"]
        staged_by_root[str(root)] = {c["metadata"].get("formula_index"): c for c in chunks if c.get("content_type") == "formula"}
    targets = []
    for spec in benchmark["formulas"]:
        index = spec["formula_index"]
        block = equations[index]
        source_page = next(page["page_idx"] + 1 for page in source["pages"] if block in page.get("blocks", []))
        pdf = _pdf_page_evidence(pdf_path, source_page, index)
        if not pdf["pdf_page_anchor_verified"]:
            raise ValueError(f"PDF page anchor not verified for formula {index}")
        staged = {}
        for root, formulas in staged_by_root.items():
            chunk = formulas.get(index)
            if chunk is None:
                raise ValueError(f"Missing staged formula {index} in {root}")
            if norm(chunk["metadata"].get("formula")) != norm(block["content"]):
                raise ValueError(f"Staging formula mismatch at index {index} in {root}")
            if chunk["metadata"].get("page_start") != source_page:
                raise ValueError(f"Staging page mismatch at index {index} in {root}")
            staged[root] = {"chunk_id": chunk["chunk_id"], "page": chunk["metadata"].get("page_start"),
                            "formula_digest": digest(norm(chunk["metadata"].get("formula")))}
        targets.append({"formula_index": index, "formula": block["content"], "page": source_page,
                        "source_block_index": block.get("block_index"), "source_bbox": block.get("bbox"),
                        "structured_content_verified": True, "pdf": pdf, "staging": staged,
                        "document": benchmark["document"]})
    return {"targets": targets, "staging_roots": [str(root) for root in staging_roots],
            "equation_count": len(equations), "all_verified": True}


def _load_chunk_index(root: Path) -> dict[str, dict[str, Any]]:
    chunks = load_json(root / "processed" / DOCUMENT / "chunks.json")["chunks"]
    return {chunk["chunk_id"]: chunk for chunk in chunks}


def classify_failure(case: dict[str, Any], target: dict[str, Any], chunks: dict[str, dict[str, Any]]) -> tuple[str, str]:
    """Classify only observable ranking/content outcomes."""
    target_id = target["staging"][str(STAGING_ROOTS[0])]["chunk_id"]
    top_ids = case.get("top5_chunk_ids") or []
    rank = case.get("rank")
    if rank == 1:
        return "success", "target_formula_is_top1"
    if target_id not in top_ids:
        top = chunks.get(top_ids[0], {}) if top_ids else {}
        metadata = top.get("metadata", {})
        if top.get("content_type") == "formula":
            return "formula_confusion", "a_different_formula_chunk_is_top1"
        if metadata.get("page_start") == target["page"]:
            return "context_competition", "same_page_non_formula_chunk_is_top1"
        return "off_target_context", "target_absent_from_top5_and_top1_is_other_content"
    return "ranking_order_failure", "target_is_in_top5_but_not_top1"


_HELDOUT_TOPICS = [
    "measuring linear association between two numeric measurements",
    "the paired price-and-volume worked calculation", "the aggregate of the first observed measurements",
    "the aggregate of the second observed measurements", "the sum of squared first measurements",
    "the sum of squared second measurements", "the symbolic association step after the intermediate totals",
    "the numerical association result in the worked example", "a dependent quantity expressed through predictors and parameters",
]


def build_heldout_cases(benchmark: dict[str, Any]) -> list[dict[str, Any]]:
    """One unseen EN/FA query per formula; none repeats a v2.2 query template."""
    cases = []
    for spec, topic in zip(benchmark["formulas"], _HELDOUT_TOPICS):
        for language, query in (("en", f"Locate the source equation used for {topic}; give its printed page."),
                                ("fa", f"معادله منبع برای «{topic}» را پیدا کن و صفحه چاپی آن را بگو.")):
            cases.append({"case_id": f"holdout-f{spec['formula_index']:02d}-{language}",
                          "formula_index": spec["formula_index"], "language": language,
                          "query": query, "split": "held_out_v23"})
    return cases


def validate_no_leakage(heldout: list[dict[str, Any]], benchmark: dict[str, Any], source: dict[str, Any]) -> dict[str, Any]:
    from tools.evaluate_formula_retrieval import build_cases

    existing_queries = {norm(row["query"]).casefold() for row in build_cases(benchmark)}
    formulas = [norm(block["content"]) for block in source_equations(source)]
    duplicate_queries = [row["case_id"] for row in heldout if norm(row["query"]).casefold() in existing_queries]
    formula_copies = [row["case_id"] for row in heldout if any(formula and formula in norm(row["query"]) for formula in formulas)]
    duplicate_ids = [case_id for case_id, count in Counter(row["case_id"] for row in heldout).items() if count > 1]
    if duplicate_queries or formula_copies or duplicate_ids:
        raise ValueError(f"Holdout leakage: queries={duplicate_queries}, formulas={formula_copies}, ids={duplicate_ids}")
    return {"heldout_case_count": len(heldout), "existing_case_count": len(build_cases(benchmark)),
            "duplicate_query_count": len(duplicate_queries), "formula_literal_copy_count": len(formula_copies),
            "duplicate_case_id_count": len(duplicate_ids), "leakage_free": True}


def analyze(benchmark: dict[str, Any], evaluation: dict[str, Any], source: dict[str, Any],
            staging_root: Path, targets: dict[str, Any]) -> dict[str, Any]:
    chunks = _load_chunk_index(staging_root)
    by_index = {target["formula_index"]: target for target in targets["targets"]}
    rows = []
    for case in evaluation["retrieval"]["cases"]:
        target = by_index[case["formula_index"]]
        category, reason = classify_failure(case, target, chunks)
        top = chunks.get((case.get("top5_chunk_ids") or [None])[0], {})
        top_md = top.get("metadata", {})
        rows.append({**case, "ground_truth_evidence": {"page": target["page"], "source_block_index": target["source_block_index"],
                    "structured_content_verified": target["structured_content_verified"], "pdf_page_anchor_verified": target["pdf"]["pdf_page_anchor_verified"],
                    "staging_formula_verified": True, "target_chunk_id": target["staging"][str(staging_root)]["chunk_id"]},
                    "observed_top1": {"chunk_id": (case.get("top5_chunk_ids") or [None])[0], "content_type": top.get("content_type"),
                                      "formula_index": top_md.get("formula_index"), "page": top_md.get("page_start")},
                    "outcome": "pass" if category == "success" else "failure", "root_cause": category,
                    "root_cause_reason": reason})
    failures = [row for row in rows if row["outcome"] == "failure"]
    metrics = {"case_count": len(rows), "failure_count": len(failures), "pass_count": len(rows) - len(failures),
               "failure_rate": len(failures) / len(rows) if rows else None,
               "recall_at_1": sum(row.get("rank") == 1 for row in rows) / len(rows) if rows else None,
               "recall_at_5": sum(row.get("rank") is not None and row["rank"] <= 5 for row in rows) / len(rows) if rows else None,
               "mrr": sum(1 / row["rank"] if row.get("rank") else 0 for row in rows) / len(rows) if rows else None}
    return {"cases": rows, "metrics": metrics, "root_cause_counts": dict(Counter(row["root_cause"] for row in rows)),
            "failure_root_cause_counts": dict(Counter(row["root_cause"] for row in failures))}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=PROJECT_ROOT / "data/staging_v23_analysis")
    args = parser.parse_args()
    benchmark, evaluation, source = load_json(BENCHMARK_PATH), load_json(EVALUATION_PATH), load_json(SOURCE_PATH)
    targets = verify_ground_truth_v23(benchmark, source, STAGING_ROOTS, PDF_PATH)
    heldout = build_heldout_cases(benchmark)
    leakage = validate_no_leakage(heldout, benchmark, source)
    analysis = analyze(benchmark, evaluation, source, STAGING_ROOTS[0], targets)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    heldout_report = {"benchmark": "business-analytics-formula-retrieval-v23-heldout", "cases": heldout, "leakage": leakage}
    report = {"task": "V2.3 Task01", "benchmark": benchmark["benchmark"],
              "method": "source-page and staged-content evidence audit; no embedding assumption",
              "ground_truth": targets, "analysis": analysis, "heldout": heldout_report}
    (args.output_dir / "formula_failure_analysis_v23.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    (args.output_dir / "heldout_formula_benchmark_v23.json").write_text(json.dumps(heldout_report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({"output_dir": str(args.output_dir), "metrics": analysis["metrics"],
                      "failure_root_cause_counts": analysis["failure_root_cause_counts"], "heldout": leakage}, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
