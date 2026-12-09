"""Local-only benchmark for Ollama models used by the PDF pipeline."""

from __future__ import annotations

import json
import os
import resource
import time
from pathlib import Path
from typing import Any

import ollama

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_PDF = PROJECT_ROOT / "data" / "raw" / "TA_Lecture_2,_Thermodynamics,_Energy_Engineering_&_Physics_Department (1).pdf"
QWEN3_VL_PREFIX = "qwen3-vl"

# Compatibility with the earlier smoke benchmark.
BENCHMARK_CASES = [
    {"id": "formula-preservation", "track": "analysis", "prompt": "Return only this formula exactly as provided: r = \\frac{x}{y}", "expected": r"r = \frac{x}{y}"},
    {"id": "structured-output", "track": "analysis", "prompt": 'Return valid JSON only: {"content_type":"formula","page":2}', "expected": '"content_type"'},
]

PDF_TASKS = [
    {"id": "pdf-analysis-page-1", "track": "analysis", "prompt": "Inspect the supplied first PDF page. Return JSON with keys content_type, page, and one_short_observation. Do not invent text that is not visible.", "markers": ("content_type", "page")},
    {"id": "pdf-qa-page-1", "track": "qa", "prompt": "Answer from the supplied first PDF page only: what is the main subject of this page? Return one concise sentence and say 'insufficient evidence' if it is not answerable.", "markers": ()},
]


def _value(value: Any, *names: str, default: Any = None) -> Any:
    for name in names:
        if isinstance(value, dict) and name in value:
            return value[name]
        if hasattr(value, name):
            return getattr(value, name)
    return default


def _rss_bytes() -> int:
    value = int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
    return value if os.uname().sysname == "Darwin" else value * 1024


def list_local_models(client: Any) -> list[dict[str, Any]]:
    """List installed tags; this never pulls or changes models."""
    models = _value(client.list(), "models", default=[]) or []
    if not isinstance(models, (list, tuple)):
        # Keeps the compatibility smoke test useful when list() is not mocked.
        models = []
    result = []
    for model in models:
        name = _value(model, "model", "name", default="")
        if name:
            result.append({"name": name, "size_bytes": _value(model, "size", default=None), "digest": _value(model, "digest", default=None), "modified_at": str(_value(model, "modified_at", default=""))})
    return result


def inspect_model(client: Any, model: str) -> dict[str, Any]:
    """Inspect an installed tag and conservatively determine vision support."""
    try:
        details = client.show(model)
        capabilities = _value(details, "capabilities", default=[]) or []
        info = _value(details, "model_info", default={}) or {}
        families = _value(_value(details, "details", default={}) or {}, "families", default=[]) or []
        # Some Ollama versions expose vision in model_info rather than capabilities.
        vision = "vision" in [str(item).lower() for item in capabilities]
        vision = vision or "vision" in json.dumps(info).lower()
        vision = vision or any(str(item).lower() in {"clip", "llava", "qwen2vl", "qwen3vl"} for item in families)
        return {"model": model, "show_ok": True, "capabilities": capabilities, "families": families, "vision": vision}
    except Exception as error:
        return {"model": model, "show_ok": False, "vision": False, "error_type": type(error).__name__, "error": str(error)}


def discover_candidates(client: Any) -> dict[str, Any]:
    """Build separate analysis/QA candidates from installed and inspectable tags."""
    installed = list_local_models(client)
    inspections = [inspect_model(client, item["name"]) for item in installed]
    usable = [item for item in inspections if item.get("show_ok")]
    vision = [item["model"] for item in usable if item.get("vision")]
    qwen3_vl = [name for name in vision if name.split(":", 1)[0].lower() == QWEN3_VL_PREFIX]
    return {"installed": installed, "inspections": inspections, "analysis_candidates": vision, "qa_candidates": [item["model"] for item in usable], "qwen3_vl_candidates": qwen3_vl, "note": "Qwen3-VL appears only when its installed tag is present and show() reports usable vision capability."}


def _pdf_image(pdf_path: Path) -> bytes | None:
    try:
        import fitz
        document = fitz.open(pdf_path)
        if not document.page_count:
            return None
        return document[0].get_pixmap(matrix=fitz.Matrix(1.25, 1.25), alpha=False).tobytes("png")
    except Exception:
        return None


def _run_case(client: Any, model: str, case: dict[str, Any], image: bytes | None = None) -> dict[str, Any]:
    started = time.perf_counter()
    before = _rss_bytes()
    record: dict[str, Any] = {"model": model, "case": case["id"], "track": case.get("track", "analysis")}
    try:
        message: dict[str, Any] = {"role": "user", "content": case["prompt"]}
        if image is not None:
            message["images"] = [image]
        response = client.chat(model=model, messages=[message], options={"temperature": 0})
        text = _value(_value(response, "message", default={}) or {}, "content", default="") or ""
        markers = case.get("markers") or ((case["expected"],) if "expected" in case else ())
        failure_labels = []
        if not text.strip():
            failure_labels.append("empty_response")
        missing = [marker for marker in markers if marker not in text]
        if missing:
            failure_labels.append("missing_expected_marker")
        accurate = not failure_labels
        record.update({"available": True, "accuracy": accurate, "contains_expected_marker": not missing,
                       "accuracy_method": "marker/non-empty heuristic", "response_length": len(text),
                       "failure_labels": failure_labels, "latency_seconds": round(time.perf_counter() - started, 3),
                       "memory_delta_bytes": max(0, _rss_bytes() - before)})
    except Exception as error:
        record.update({"available": False, "accuracy": False, "failure_labels": ["provider_unavailable"],
                       "latency_seconds": round(time.perf_counter() - started, 3),
                       "memory_delta_bytes": max(0, _rss_bytes() - before), "error_type": type(error).__name__, "error": str(error)})
    return record


def _measured_default(results: list[dict[str, Any]], track: str, candidates: list[str]) -> str | None:
    """Select only a candidate passing every measured case in its track."""
    track_rows = {}
    for row in results:
        if row.get("track") == track and row.get("model") in candidates:
            track_rows.setdefault(row["model"], []).append(row)
    eligible = [rows for model, rows in track_rows.items()
                if rows and all(row.get("available") and row.get("accuracy") for row in rows)]
    if not eligible:
        return None
    rows = min(eligible, key=lambda group: (sum(row.get("latency_seconds", float("inf")) for row in group), group[0]["model"]))
    return rows[0]["model"]


def run_benchmark(models: list[str], output_path: str | Path | None = None, *, pdf_path: str | Path | None = None, client: Any | None = None) -> dict[str, Any]:
    """Measure local availability, accuracy markers, latency and process RSS."""
    client = client or ollama.Client()
    pdf = Path(pdf_path or DEFAULT_PDF)
    inventory = discover_candidates(client)
    image = _pdf_image(pdf) if pdf.is_file() else None
    cases = list(BENCHMARK_CASES) + (PDF_TASKS if image is not None else [])
    results = [_run_case(client, model, case, image if case in PDF_TASKS else None) for model in models for case in cases]
    report = {"benchmark": "local-ollama-pdf-v23", "models_requested": models, "inventory": inventory,
              "pdf": {"path": str(pdf), "exists": pdf.is_file(), "first_page_image_available": image is not None},
              "tracks": {"analysis": "content/formula extraction and structured interpretation", "qa": "question answering from the PDF page; scores are kept separate"},
              "metrics": {"accuracy": "deterministic marker/non-empty heuristic, not human quality scoring", "memory": "client-process max RSS delta; Ollama daemon/model memory is not exposed by this benchmark"},
              "results": results,
              "selection": {"analysis_default": _measured_default(results, "analysis", inventory["analysis_candidates"]), "qa_default": _measured_default(results, "qa", inventory["qa_candidates"]),
                            "validation": "all measured cases in a track must pass; failure labels never train a model"},
              "note": "Measured local results only. Held-out benchmark failures are labels for reporting, not training data. No model was downloaded; an unavailable or unverified model is not selected."}
    if output_path:
        path = Path(output_path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    return report
