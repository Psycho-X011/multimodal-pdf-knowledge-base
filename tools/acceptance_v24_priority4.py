"""Build the independent V2.4 Priority 4 retrieval acceptance set.

This set is intentionally separate from the existing V2.4 and V2.3 sets.
Queries refer to verified topic ordinals only; they contain neither source
formula literals nor copied benchmark wording.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from tools.acceptance_v24 import (DEFAULT_BENCHMARK, _equations, _norm,
                                  load_json, validate_independence)

DEFAULT_OUTPUT = Path(__file__).resolve().parents[1] / "data/staging_v24_acceptance/acceptance_set_v24_priority4.json"


def generate_priority4_cases(benchmark: dict) -> list[dict]:
    templates = {
        "en": (
            "Locate the documented source item for {topic}; report its printed page.",
            "Which source passage identifies {topic}? Separate it from adjacent calculations and cite the page.",
        ),
        "fa": (
            "مورد مستند منبع برای «{topic}» را پیدا کن و صفحه چاپی آن را گزارش بده.",
            "کدام بخش منبع «{topic}» را مشخص می‌کند؟ آن را از محاسبات مجاور جدا کن و صفحه را بگو.",
        ),
    }
    cases = []
    for spec in benchmark["formulas"]:
        for language in ("en", "fa"):
            topic = spec["topic_en"] if language == "en" else spec["topic_fa"]
            for variant, template in enumerate(templates[language], 1):
                cases.append({
                    "case_id": f"v24-p4-f{spec['formula_index']:02d}-{language}-{variant}",
                    "formula_index": spec["formula_index"], "language": language,
                    "variant": variant, "query": template.format(topic=topic),
                    "split": "independent_acceptance_v24_priority4",
                })
    return cases


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--benchmark", type=Path, default=DEFAULT_BENCHMARK)
    parser.add_argument("--source", type=Path)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()
    benchmark = load_json(args.benchmark)
    source = load_json(args.source or Path(__file__).resolve().parents[1] / benchmark["source"])
    cases = generate_priority4_cases(benchmark)
    independence = validate_independence(cases, benchmark, source)
    report = {
        "benchmark": "business-analytics-formula-retrieval-v24-priority4-independent-acceptance",
        "cases": cases, "independence": independence,
        "evaluation": {"status": "not_run", "reason": "No ranking input supplied"},
        "notes": [
            "Generated from verified formula ordinals and topic labels only.",
            "Independent of held-out data and excluded from tuning.",
            "Formula source text remains absent from every query.",
        ],
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({"output": str(args.output), "independence": independence}, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
