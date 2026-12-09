"""V2.4 Priority 3/5 local-only Qwen-VL benchmark.

This module inspects installed Ollama tags and benchmarks only verified staging
images. It never writes production data, pulls models, or changes extraction or
ranking code. A model that is not installed is reported as unavailable.
"""

from __future__ import annotations

import argparse
import base64
import hashlib
import json
import os
import re
import resource
import shutil
import subprocess
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Any

import ollama

# Make direct ``python tools/benchmark_vision_v24.py`` work from any cwd.
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from llm.model_benchmark import discover_candidates, list_local_models, inspect_model
from tools.evaluate_math_ocr import score_prediction, structure_fields

ROOT = Path(__file__).resolve().parents[1]
REPORT = ROOT / "data/staging_v23/tasks05_06/report_fa.json"
FORMULAS = ROOT / "data/staging_phase03/math_ocr/ground_truth.json"
DEFAULT_OUTPUT = ROOT / "data/staging_v24/vision_benchmark_v24.json"
MODELS = ("qwen2.5vl:7b", "qwen3-vl:8b")
QWEN3_VL_TAG = "qwen3-vl:8b"
MIN_FREE_BYTES_FOR_PULL = 8 * 1024**3


def _rss() -> int:
    value = int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
    return value if os.uname().sysname == "Darwin" else value * 1024


def _canonical_latex(value: str | None) -> str:
    """Conservative notation equivalence, not symbolic algebra."""
    text = value or ""
    text = text.replace("\\sum", "\\Sigma")
    text = re.sub(r"\\(?:left|right)\b", "", text)
    text = re.sub(r"\\(?:mathrm|mathsf)\s*\{([^{}]*)\}", r"\1", text)
    text = re.sub(r"\s+", " ", text).strip()
    text = re.sub(r"\s*([{}=+\-*/(),])\s*", r"\1", text)
    text = re.sub(r"\\(frac|sqrt)\s+", r"\\\1", text)
    return text


def equivalent_latex(expected: str, actual: str | None) -> bool:
    return bool(actual is not None and _canonical_latex(expected) == _canonical_latex(actual))


def _json_text(text: str) -> Any:
    fenced = re.search(r"```(?:json)?\s*(.*?)\s*```", text or "", flags=re.S | re.I)
    candidate = fenced.group(1) if fenced else text
    try:
        return json.loads(candidate)
    except (TypeError, json.JSONDecodeError):
        return None


def _visual_score(case: dict[str, Any], text: str) -> dict[str, Any]:
    parsed = _json_text(text)
    raw = (text or "").casefold()
    truth = case["ground_truth"]
    kind = case["kind"]
    anchors = [str(x).casefold() for key in ("anchors", "labels", "series", "axes") for x in truth.get(key, [])]
    anchor_hits = sum(anchor in raw for anchor in anchors)
    if kind == "table":
        rows = parsed.get("table", []) if isinstance(parsed, dict) else []
        structure = bool(isinstance(parsed, dict) and rows and len(rows) >= truth["rows"])
    elif kind == "chart":
        structure = bool(isinstance(parsed, dict) and ("data" in parsed or "lines" in parsed))
    else:
        structure = bool(isinstance(parsed, dict) or text.strip())
    return {"json_valid": parsed is not None, "anchor_hits": anchor_hits,
            "anchor_count": len(anchors), "structure_exact": structure,
            "exact": False, "equivalent": False}


def _prompt(case: dict[str, Any]) -> str:
    if case["kind"] == "formula":
        return ("Transcribe only the mathematical notation visible in the image. "
                "Return JSON only with keys latex and uncertainty. Do not solve or correct it.")
    if case["kind"] == "table":
        return "Read the supplied table. Return JSON only with a table array, preserving every visible row and cell."
    if case["kind"] == "chart":
        return "Read the supplied chart. Return JSON only with axes, labels, lines/data, and feasible_region when visible."
    return "Inspect this supplied page image. Return JSON only with page_type and one_short_observation; do not invent text."


def _cases() -> list[dict[str, Any]]:
    formula_data = json.loads(FORMULAS.read_text(encoding="utf-8"))
    cases = []
    for item in formula_data["cases"]:
        source = ROOT / item["image_path"]
        preserved = ROOT / "data/staging_v23/tasks05_06/formula_images" / f"{item['case_id']}.jpg"
        image_path = source if source.is_file() else preserved
        cases.append({**item, "kind": "formula", "image_path": str(image_path),
                      "ground_truth_verified": bool(item.get("exact_latex") and item.get("provenance")),
                      "image_sha256": hashlib.sha256(image_path.read_bytes()).hexdigest() if image_path.is_file() else None})
    report = json.loads(REPORT.read_text(encoding="utf-8"))
    for item in report["visual"]:
        image_path = Path(item["image"]["preserved_image"])
        cases.append({"case_id": item["case_id"], "kind": item["kind"],
                      "image_path": str(image_path), "ground_truth": item["ground_truth"],
                      "ground_truth_verified": bool(item.get("ground_truth")),
                      "image_sha256": hashlib.sha256(image_path.read_bytes()).hexdigest() if image_path.is_file() else None})
    page = ROOT / "data/staging_v21/thermo_render/page_1.png"
    cases.append({"case_id": "thermo_page_1", "kind": "page", "image_path": str(page),
                  "ground_truth": {"verification": "preserved staging page image; no invented semantic labels"},
                  "ground_truth_verified": True,
                  "image_sha256": hashlib.sha256(page.read_bytes()).hexdigest() if page.is_file() else None})
    return cases


def _run_case(client: Any, model: str, case: dict[str, Any]) -> dict[str, Any]:
    started = time.perf_counter()
    before = _rss()
    row: dict[str, Any] = {"model": model, "case_id": case["case_id"], "kind": case["kind"]}
    try:
        image = Path(case["image_path"]).read_bytes()
        response = client.chat(model=model, messages=[{"role": "user", "content": _prompt(case), "images": [image]}],
                               options={"temperature": 0, "num_predict": 2048})
        message = response.get("message", {}) if isinstance(response, dict) else getattr(response, "message", {})
        text = message.get("content", "") if isinstance(message, dict) else getattr(message, "content", "")
        row.update({"available": True, "response": text, "latency_seconds": round(time.perf_counter() - started, 3),
                    "process_rss_delta_bytes": max(0, _rss() - before)})
        if case["kind"] == "formula":
            parsed = _json_text(text)
            latex = parsed.get("latex") if isinstance(parsed, dict) else None
            scores = score_prediction(case, latex)
            row["scores"] = {"exact": scores["exact"], "equivalent": equivalent_latex(case["exact_latex"], latex),
                              "structure_exact": scores["structure_exact"], "structure_accuracy": scores["structure_accuracy"],
                              "symbol_accuracy": scores["symbol_accuracy"], "latex": latex}
        else:
            row["scores"] = _visual_score(case, text)
    except Exception as error:
        row.update({"available": False, "response": None, "latency_seconds": round(time.perf_counter() - started, 3),
                    "process_rss_delta_bytes": max(0, _rss() - before),
                    "error": {"type": type(error).__name__, "message": str(error)}})
    return row


def resource_snapshot() -> dict[str, Any]:
    usage = shutil.disk_usage(ROOT)
    memory = None
    try:
        memory = int(subprocess.check_output(["sysctl", "-n", "hw.memsize"], text=True).strip())
    except (OSError, ValueError, subprocess.CalledProcessError):
        pass
    return {"platform": os.uname().sysname, "machine": os.uname().machine,
            "cpu_count": os.cpu_count(), "memory_bytes": memory,
            "disk_free_bytes": usage.free, "disk_total_bytes": usage.total}


def storage_first_decision(resources: dict[str, Any], *, required_bytes: int = MIN_FREE_BYTES_FOR_PULL) -> dict[str, Any]:
    """Decide whether a model pull is storage-safe before any pull can happen."""
    free = int(resources.get("disk_free_bytes") or 0)
    return {
        "checked_before_pull": True,
        "free_bytes": free,
        "required_bytes": required_bytes,
        "safety_margin_bytes": max(0, free - required_bytes),
        "sufficient": free >= required_bytes,
        "policy": "require at least 8 GiB free for the model blob and transient layers",
    }


def qwen3_vl_pull_decision(inventory: dict[str, Any], resources: dict[str, Any]) -> dict[str, Any]:
    """Return an auditable decision; this benchmark intentionally never pulls."""
    inspected = next((row for row in inventory.get("inspections", [])
                      if row.get("model") == QWEN3_VL_TAG), None)
    installed = QWEN3_VL_TAG in {row.get("name") for row in inventory.get("installed", [])}
    compatible = bool(installed and inspected and inspected.get("show_ok") and inspected.get("vision"))
    storage = storage_first_decision(resources)
    if compatible and storage["sufficient"]:
        reason = "already installed and locally verified as vision-capable; pull is unnecessary"
    elif not installed:
        reason = "official candidate is not installed; local compatibility cannot be verified, so no pull is attempted"
    elif not inspected or not inspected.get("show_ok"):
        reason = "installed-tag inspection failed; no pull is attempted"
    elif not inspected.get("vision"):
        reason = "installed tag is not vision-capable; no pull is attempted"
    else:
        reason = "storage preflight failed; no pull is attempted"
    return {
        "tag": QWEN3_VL_TAG,
        "official_candidate": True,
        "installed": installed,
        "compatible_local": compatible,
        "storage": storage,
        "attempted": False,
        "decision": "use_existing" if compatible else "not_downloaded",
        "reason": reason,
    }


def run(models: list[str] | None = None, output: str | Path | None = None, client: Any | None = None) -> dict[str, Any]:
    client = client or ollama.Client()
    requested = models or list(MODELS)
    resources = resource_snapshot()
    inventory = discover_candidates(client)
    installed = {item["name"] for item in list_local_models(client)}
    cases = _cases()
    results = []
    for model in requested:
        if model not in installed:
            results.extend({"model": model, "case_id": case["case_id"], "kind": case["kind"],
                            "available": False, "skipped": True,
                            "error": {"type": "ModelUnavailable", "message": "tag is not installed; no pull in benchmark"}}
                           for case in cases)
        else:
            inspection = inspect_model(client, model)
            if not inspection.get("vision"):
                results.extend({"model": model, "case_id": case["case_id"], "kind": case["kind"],
                                "available": False, "skipped": True,
                                "error": {"type": "NotVisionCapable", "message": "installed tag lacks vision capability"}}
                               for case in cases)
            else:
                results.extend(_run_case(client, model, case) for case in cases)
    summary = {}
    for model in requested:
        rows = [r for r in results if r["model"] == model]
        available = [r for r in rows if r.get("available")]
        formula = [r for r in available if r["kind"] == "formula"]
        visual = [r for r in available if r["kind"] != "formula"]
        summary[model] = {"available_cases": len(available), "case_count": len(rows),
                          "formula_exact": sum(r["scores"]["exact"] for r in formula),
                          "formula_equivalent": sum(r["scores"]["equivalent"] for r in formula),
                          "formula_structure": sum(r["scores"]["structure_exact"] for r in formula),
                          "formula_count": len(formula),
                          "visual_structure": sum(r["scores"]["structure_exact"] for r in visual),
                          "visual_count": len(visual),
                          "mean_latency_seconds": round(sum(r["latency_seconds"] for r in available) / len(available), 3) if available else None,
                          "max_process_rss_delta_bytes": max((r["process_rss_delta_bytes"] for r in available), default=None)}
    report = {"benchmark": "V2.4-priority-3-and-5-vision", "models_requested": requested,
              "inventory": inventory, "resources": resources, "storage_first": storage_first_decision(resources),
              "cases": cases,
              "results": results, "summary": summary,
              "pull": qwen3_vl_pull_decision(inventory, resources),
              "limitations": ["Exact is literal LaTeX equality.", "Equivalent is conservative canonical LaTeX notation, not symbolic algebra.",
                              "Structure is deterministic field/shape checking; visual cases have verified anchors but not invented full transcription labels.",
                              "Memory is client-process RSS delta and model blob size; Ollama daemon memory is not exposed by this API.",
                              "No production paths were written; output is staging only."]}
    if output:
        path = Path(output); path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return report


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--model", action="append", dest="models")
    args = parser.parse_args()
    report = run(args.models, args.output)
    print(json.dumps(report["summary"], indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
