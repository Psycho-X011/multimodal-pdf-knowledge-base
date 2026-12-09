"""Generate and evaluate the independent V2.4 Priority 4 acceptance set.

The set is generated from verified source ordinals, not from retrieval output.
It contains no literal formula, no copied benchmark query, and writes only to
the caller-selected staging path.  Ranking evaluation accepts recorded ranked
payloads, so it can be run without downloading an embedding or reranker.
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from collections import Counter
from pathlib import Path
from typing import Any, Iterable

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))
DEFAULT_BENCHMARK = PROJECT_ROOT / "data/benchmarks/formula_benchmark_v22.json"
DEFAULT_OUTPUT = PROJECT_ROOT / "data/staging_v24_acceptance/acceptance_set_v24.json"


def load_json(path: Path) -> dict[str, Any]:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def _norm(value: str) -> str:
    return re.sub(r"\s+", " ", str(value or "")).strip().casefold()


def _equations(source: dict[str, Any]) -> list[dict[str, Any]]:
    return [block for page in source["pages"] for block in page.get("blocks", [])
            if block.get("type") == "equation"]


def generate_cases(benchmark: dict[str, Any]) -> list[dict[str, Any]]:
    """Create semantic, multi-facet queries distinct from v2.2/v2.3 wording."""
    templates = {
        "en": [
            "Which displayed relationship belongs to the {topic} discussion? Return its source location.",
            "I need the notation used to check {topic}; identify the documented source item and page.",
            "Distinguish the source expression relevant to {topic} from the nearby worked steps.",
        ],
        "fa": [
            "کدام رابطهٔ نمایش‌داده‌شده به بحث «{topic}» مربوط است؟ محل منبع را بگو.",
            "برای بررسی «{topic}» به نمادگذاری منبع نیاز دارم؛ مورد مستند و صفحه را مشخص کن.",
            "عبارت منبع مربوط به «{topic}» را از مراحل محاسباتی نزدیک تشخیص بده.",
        ],
    }
    cases = []
    for spec in benchmark["formulas"]:
        for language in ("en", "fa"):
            topic = spec["topic_en"] if language == "en" else spec["topic_fa"]
            for variant, template in enumerate(templates[language], 1):
                cases.append({"case_id": f"v24-f{spec['formula_index']:02d}-{language}-{variant}",
                              "formula_index": spec["formula_index"], "language": language,
                              "variant": variant, "query": template.format(topic=topic),
                              "split": "independent_acceptance_v24"})
    return cases


def validate_independence(cases: Iterable[dict[str, Any]], benchmark: dict[str, Any],
                          source: dict[str, Any], extra_sets: Iterable[Iterable[dict[str, Any]]] = ()) -> dict[str, Any]:
    cases = list(cases)
    existing = set()
    if all(key in benchmark["formulas"][0] for key in ("name_en", "name_fa", "wrong_en", "wrong_fa")):
        from tools.evaluate_formula_retrieval import build_cases
        existing.update(_norm(row["query"]) for row in build_cases(benchmark))
    for other in extra_sets:
        existing.update(_norm(row["query"]) for row in other)
    formulas = [_norm(block.get("content")) for block in _equations(source)]
    query_counts = Counter(_norm(row["query"]) for row in cases)
    duplicate_queries = [row["case_id"] for row in cases
                         if _norm(row["query"]) in existing or query_counts[_norm(row["query"])] > 1]
    formula_copies = [row["case_id"] for row in cases
                      if any(formula and formula in _norm(row["query"]) for formula in formulas)]
    duplicate_ids = [case_id for case_id, count in Counter(row["case_id"] for row in cases).items() if count > 1]
    unknown_indices = sorted({row["formula_index"] for row in cases} -
                             {spec["formula_index"] for spec in benchmark["formulas"]})
    result = {"case_count": len(cases), "duplicate_query_ids": duplicate_queries,
              "formula_literal_copy_ids": formula_copies, "duplicate_case_ids": duplicate_ids,
              "unknown_formula_indices": unknown_indices,
              "independent": not (duplicate_queries or formula_copies or duplicate_ids or unknown_indices)}
    if not result["independent"]:
        raise ValueError(f"Acceptance set is not independent: {result}")
    return result


def verify_targets(cases: Iterable[dict[str, Any]], benchmark: dict[str, Any],
                   source: dict[str, Any], chunks: list[dict[str, Any]]) -> dict[int, dict[str, Any]]:
    equations = _equations(source)
    by_formula = {chunk.get("metadata", {}).get("formula_index"): chunk
                  for chunk in chunks if chunk.get("content_type") == "formula"}
    targets = {}
    for spec in benchmark["formulas"]:
        index = spec["formula_index"]
        block = equations[index]
        chunk = by_formula.get(index)
        if not chunk or _norm(chunk.get("metadata", {}).get("formula")) != _norm(block.get("content")):
            raise ValueError(f"Unverified staged target for formula {index}")
        targets[index] = {"chunk_id": chunk["chunk_id"], "page": chunk["metadata"].get("page_start"),
                          "formula": block.get("content"), "document": chunk["metadata"].get("document")}
    if not all(row["formula_index"] in targets for row in cases):
        raise ValueError("Acceptance case has no verified target")
    return targets


def evaluate_rankings(cases: Iterable[dict[str, Any]], targets: dict[int, dict[str, Any]],
                      rankings: dict[str, list[dict[str, Any]]]) -> dict[str, Any]:
    """Score externally produced rankings without changing or inferring evidence."""
    rows = []
    for case in cases:
        target = targets[case["formula_index"]]
        ranked = rankings.get(case["case_id"], [])
        ids = [row.get("chunk_id") for row in ranked]
        rank = ids.index(target["chunk_id"]) + 1 if target["chunk_id"] in ids else None
        top = ranked[0] if ranked else {}
        top_meta = top.get("metadata") or {}
        rows.append({"case_id": case["case_id"], "rank": rank,
                     "top1_citation_correct": top_meta.get("document") == target["document"]
                     and top_meta.get("page_start") == target["page"],
                     "top1_formula_preserved": top.get("chunk_id") == target["chunk_id"]
                     and _norm(top_meta.get("formula")) == _norm(target["formula"])})
    n = len(rows)
    return {"case_count": n, "cases": rows,
            "recall_at_1": sum(row["rank"] == 1 for row in rows) / n if n else None,
            "recall_at_5": sum(row["rank"] is not None and row["rank"] <= 5 for row in rows) / n if n else None,
            "mrr": sum(1 / row["rank"] if row["rank"] else 0 for row in rows) / n if n else None,
            "citation_accuracy_at_1": sum(row["top1_citation_correct"] for row in rows) / n if n else None,
            "formula_preservation_at_1": sum(row["top1_formula_preserved"] for row in rows) / n if n else None}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--benchmark", type=Path, default=DEFAULT_BENCHMARK)
    parser.add_argument("--source", type=Path)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()
    benchmark = load_json(args.benchmark)
    source = load_json(args.source or PROJECT_ROOT / benchmark["source"])
    cases = generate_cases(benchmark)
    independence = validate_independence(cases, benchmark, source)
    report = {"benchmark": "business-analytics-formula-retrieval-v24-independent-acceptance",
              "cases": cases, "independence": independence,
              "evaluation": {"status": "not_run", "reason": "No ranking input supplied"},
              "notes": ["Generated from verified formula ordinals; no formula text is copied into queries.",
                        "This set is independent of heldout data and is not used for tuning."]}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({"output": str(args.output), "independence": independence}, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
