"""Evaluate local Ollama math OCR against manually verified image ground truth.

This evaluator never pulls models. It only uses models named in ``--model`` that
are already available through the literal loopback Ollama API.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Any

# Make direct ``python tools/evaluate_math_ocr.py`` work from any cwd.
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from extraction.math_ocr import MODEL, MathOCR


STRUCTURE_PATTERNS = {
    "fraction": r"\\frac\s*\{",
    "subscript": r"(?:_|\\_)",
    "superscript": r"(?:\^|\\\^)",
    "matrix": r"(?:matrix|\\begin\s*\{(?:b|p|B|P|v|V)?matrix\})",
    "root": r"\\sqrt\b",
}


def structure_fields(latex: str) -> dict[str, bool]:
    """Return deterministic structural labels from a LaTeX string."""
    return {name: bool(re.search(pattern, latex))
            for name, pattern in STRUCTURE_PATTERNS.items()}


def symbol_tokens(latex: str) -> list[str]:
    """Tokenize visible symbols and LaTeX commands for a stable partial score."""
    return re.findall(r"\\[A-Za-z]+|[A-Za-z]+|\d+(?:\.\d+)?|[^\s]", latex)


def score_prediction(expected: dict[str, Any], predicted: str | None) -> dict[str, Any]:
    """Calculate exact, symbol, and structure scores for one prediction."""
    actual = predicted or ""
    expected_latex = expected["exact_latex"]
    expected_symbols = Counter(symbol_tokens(expected_latex))
    actual_symbols = Counter(symbol_tokens(actual))
    overlap = sum((expected_symbols & actual_symbols).values())
    total = sum(expected_symbols.values())
    expected_structure = expected["structure"]
    actual_structure = structure_fields(actual)
    structure_keys = tuple(expected_structure)
    structure_correct = (sum(actual_structure[key] == expected_structure[key]
                             for key in structure_keys)
                         if predicted is not None else 0)
    return {
        "exact": actual == expected_latex,
        "symbol_accuracy": overlap / total if total else 1.0,
        "symbol_overlap": overlap,
        "expected_symbol_count": total,
        "structure": actual_structure,
        "structure_exact": (predicted is not None and
                             all(actual_structure[key] == expected_structure[key]
                                 for key in structure_keys)),
        "structure_accuracy": structure_correct / len(structure_keys),
        "uncertain": bool(predicted is None or not actual.strip()),
    }


def evaluate(dataset: dict[str, Any], models: list[str], endpoint: str,
             timeout: float) -> dict[str, Any]:
    """Run each selected installed model over every ground-truth case."""
    cases = dataset["cases"]
    output: dict[str, Any] = {
        "benchmark": "math-ocr-task03-v22",
        "endpoint": endpoint,
        "models": models,
        "case_count": len(cases),
        "results": [],
        "limitations": [
            "Exact score is literal LaTeX string equality.",
            "Symbol score is token multiset overlap, not mathematical equivalence.",
            "Models were not downloaded by this evaluator.",
        ],
    }
    for model in models:
        ocr = MathOCR(endpoint=endpoint, timeout=timeout, model=model)
        for case in cases:
            started = time.monotonic()
            result = ocr.recognize(case["image_path"], page=case["page"],
                                   bbox=case["bbox"], provenance=case["provenance"])
            scores = score_prediction(case, result.get("latex"))
            output["results"].append({
                "model": model, "case_id": case["case_id"],
                "status": result["status"], "latex": result["latex"],
                "model_uncertainty": result["model_uncertainty"],
                "uncertainty": scores["uncertain"],
                "case_structure": case["structure"],
                "latency_seconds": round(time.monotonic() - started, 3),
                "scores": scores,
                "error": result["error"],
            })
    for model in models:
        rows = [row for row in output["results"] if row["model"] == model]
        output.setdefault("summary", {})[model] = {
            "exact_accuracy": sum(row["scores"]["exact"] for row in rows) / len(rows),
            "symbol_accuracy": sum(row["scores"]["symbol_accuracy"] for row in rows) / len(rows),
            "fraction_accuracy": sum(row["latex"] is not None and
                                     row["scores"]["structure"]["fraction"] ==
                                     row["case_structure"]["fraction"] for row in rows) / len(rows),
            "subscript_accuracy": sum(row["latex"] is not None and
                                      row["scores"]["structure"]["subscript"] ==
                                      row["case_structure"]["subscript"] for row in rows) / len(rows),
            "matrix_accuracy": sum(row["latex"] is not None and
                                   row["scores"]["structure"]["matrix"] ==
                                   row["case_structure"]["matrix"] for row in rows) / len(rows),
            "structure_accuracy": sum(row["scores"]["structure_accuracy"] for row in rows) / len(rows),
            "uncertainty_rate": sum(row["uncertainty"] for row in rows) / len(rows),
            "mean_latency_seconds": round(sum(row["latency_seconds"] for row in rows) / len(rows), 3),
        }
    return output


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", type=Path, default=Path("data/staging_phase03/math_ocr/ground_truth.json"))
    parser.add_argument("--output", type=Path, default=Path("data/staging_phase03/math_ocr/evaluation.json"))
    parser.add_argument("--model", action="append", dest="models")
    parser.add_argument("--endpoint", default="http://127.0.0.1:11434/api/generate")
    parser.add_argument("--timeout", type=float, default=180)
    args = parser.parse_args()
    dataset = json.loads(args.dataset.read_text(encoding="utf-8"))
    models = args.models or [MODEL]
    result = evaluate(dataset, models, args.endpoint, args.timeout)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps(result.get("summary", {}), indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
