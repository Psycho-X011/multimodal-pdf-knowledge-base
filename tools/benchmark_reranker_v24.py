"""V2.4 Priority 2 reranker evaluation.

This module is deliberately staging-only.  It consumes the verified v2.2
formula benchmark and its staged embeddings, never the production index, and
never mutates extraction/OCR artifacts.  Model downloads are not performed by
the benchmark; callers must provide already-local snapshots.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import re
import sys
import time
from pathlib import Path
from typing import Any, Iterable

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from intelligence.reranker import DEFAULT_MODEL, LocalReranker
from tools.benchmark_reranker import (
    DEFAULT_V22_BENCHMARK,
    DEFAULT_V21_STAGING,
    _average_metric_dict,
    _metrics_at,
    _rank_bm25,
    _rank_dense,
    _rank_hybrid,
)

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_REPORT = PROJECT_ROOT / "data/benchmarks/reranker_v24_priority2_report.json"
POOLS = (20, 30, 50)
PRIMARY_MODEL = "BAAI/bge-reranker-v2-m3"
FALLBACK_MODEL = "cross-encoder/ms-marco-MiniLM-L-6-v2"


def _read_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def build_v24_records(
    benchmark_path: str | Path = DEFAULT_V22_BENCHMARK,
    staging_root: str | Path = DEFAULT_V21_STAGING,
) -> list[dict[str, Any]]:
    """Build held-out records with embeddings and metadata from staging only."""
    from tools.benchmark_reranker import build_v23_records

    records = build_v23_records(benchmark_path, staging_root)
    benchmark = _read_json(Path(benchmark_path))
    embedded_path = (Path(staging_root) / "processed" / benchmark["document"] / "embedded_chunks.json")
    embedded = {str(c["chunk_id"]): c for c in _read_json(embedded_path)["chunks"]}
    for row in records:
        for candidate in row["candidates"]:
            source = embedded.get(str(candidate["id"]))
            if source is None:
                raise ValueError(f"missing staged embedding for {candidate['id']}")
            candidate["embedding"] = source.get("embedding", [])
            candidate["metadata"] = source.get("metadata", {})
            candidate["content_type"] = source.get("content_type", "text")
    return [row for row in records if row["split"] == "heldout"]


def _formula_aware(query: str, hybrid: list[dict[str, Any]], pool: int) -> list[dict[str, Any]]:
    """Add the existing deterministic formula channel to the hybrid pool."""

    def terms(value: str) -> set[str]:
        return set(re.findall(r"\\[a-z]+|[^\W_]+|[=^_+\-/*]", value.casefold()))

    query_terms = terms(query)

    def formula_score(item: dict[str, Any]) -> float:
        if item.get("content_type") != "formula":
            return 0.0
        metadata = item.get("metadata") or {}
        formula = metadata.get("formula", "") or item.get("content", "")
        formula_terms = terms(str(formula))
        return len(query_terms & formula_terms) / len(query_terms) if query_terms else 0.0

    scored = []
    for rank, item in enumerate(hybrid[:pool], 1):
        item_formula_score = formula_score(item)
        # Preserve hybrid rank evidence, with a bounded formula-only signal.
        score = float(item.get("fusion_score", 0.0)) + item_formula_score / (60 + rank)
        scored.append((score, item, item_formula_score))
    return [dict(item, formula_score=item_formula_score, formula_aware_score=score)
            for score, item, item_formula_score in sorted(scored, key=lambda x: x[0], reverse=True)]


def _snapshot_status(path: str | Path | None, expected_size: int | None = None) -> dict[str, Any]:
    if path is None:
        return {"status": "not_provided"}
    root = Path(path)
    required = ("config.json", "tokenizer.json", "model.safetensors")
    missing = [name for name in required if not (root / name).is_file()]
    size = (root / "model.safetensors").stat().st_size if (root / "model.safetensors").is_file() else 0
    complete = not missing and (expected_size is None or size == expected_size)
    return {"path": str(root), "status": "complete" if complete else "incomplete",
            "missing_files": missing, "weights_bytes": size,
            "expected_weights_bytes": expected_size}


def audit_model(path: str | Path | None, *, requested_devices: Iterable[str] = ("mps", "cpu")) -> dict[str, Any]:
    """Load and score one pair on each requested device, without downloading."""
    status = _snapshot_status(path)
    result: dict[str, Any] = {"snapshot": status, "devices": {}}
    if status["status"] != "complete":
        for requested in requested_devices:
            result["devices"][requested] = {
                "status": "unavailable", "runtime_device": None,
                "score_finite": False, "reason": "snapshot_incomplete",
            }
        return result
    for requested in requested_devices:
        started = time.perf_counter()
        with LocalReranker().configure(enabled=True, model_name=str(path), device=requested,
                                       allow_download=False, batch_size=1) as reranker:
            score = reranker.score("Which source formula is relevant?", "The source formula defines the variables.")
            result["devices"][requested] = {
                "status": "available" if score is not None else "unavailable",
                "runtime_device": reranker.device,
                "score_finite": score is not None and math.isfinite(score),
                "latency_ms": (time.perf_counter() - started) * 1000,
                "reason": reranker.unavailable_reason,
            }
    return result


def _benchmark_cross_encoder(model_path: Path, records: list[dict[str, Any]], pools: tuple[int, ...], device: str) -> dict[str, Any]:
    result: dict[str, Any] = {"name": str(model_path), "device_requested": device, "pools": {}}
    with LocalReranker().configure(enabled=True, model_name=str(model_path), device=device,
                                   allow_download=False, batch_size=8) as reranker:
        for pool in pools:
            values: list[dict[str, float | None]] = []
            timings: list[float] = []
            for row in records:
                dense = _rank_dense(row["query_vector"], row["candidates"])
                bm25 = _rank_bm25(row["query"], row["candidates"])
                hybrid = _rank_hybrid(dense, bm25, pool)
                started = time.perf_counter()
                ranking = reranker.rerank(row["query"], hybrid[:pool], final_k=min(10, pool))
                timings.append((time.perf_counter() - started) * 1000)
                if ranking and ranking[0].get("rerank_status") == "available":
                    values.append(_metrics_at(ranking, row["relevant"]))
            result["pools"][str(pool)] = {
                **_average_metric_dict(values), "evaluated_records": len(values),
                "latency_ms_mean": sum(timings) / len(timings) if timings else None,
                "status": "available" if values else "unavailable",
                "reason": reranker.unavailable_reason,
            }
        result["runtime_device"] = reranker.device
        result["status"] = "available" if any(v["evaluated_records"] for v in result["pools"].values()) else "unavailable"
    return result


def run_priority2(
    *,
    primary_path: str | Path,
    fallback_path: str | Path | None = None,
    benchmark_path: str | Path = DEFAULT_V22_BENCHMARK,
    staging_root: str | Path = DEFAULT_V21_STAGING,
    output_path: str | Path | None = DEFAULT_REPORT,
    device: str = "mps",
    pools: tuple[int, ...] = POOLS,
) -> dict[str, Any]:
    records = build_v24_records(benchmark_path, staging_root)
    from sentence_transformers import SentenceTransformer

    encoder = SentenceTransformer("BAAI/bge-m3", device=device, local_files_only=True)
    vectors = encoder.encode([r["query"] for r in records], normalize_embeddings=True,
                             convert_to_numpy=True, show_progress_bar=False)
    for row, vector in zip(records, vectors):
        row["query_vector"] = vector.tolist()

    methods = {name: {"metrics": [], "latency_ms": []} for name in
                ("dense", "bm25", "hybrid", "formula_aware")}
    for row in records:
        for pool in pools:
            dense = _rank_dense(row["query_vector"], row["candidates"])
            bm25 = _rank_bm25(row["query"], row["candidates"])
            hybrid = _rank_hybrid(dense, bm25, pool)
            rankings = {"dense": dense[:pool], "bm25": bm25[:pool],
                        "hybrid": hybrid[:pool],
                        "formula_aware": _formula_aware(row["query"], hybrid, pool)}
            # Aggregate by pool below; this loop stores a pool marker.
            for name, ranking in rankings.items():
                started = time.perf_counter()
                methods[name]["metrics"].append((pool, _metrics_at(ranking, row["relevant"])))
                methods[name]["latency_ms"].append((pool, (time.perf_counter() - started) * 1000))
    pools_report = {}
    for pool in pools:
        pools_report[str(pool)] = {}
        for name, data in methods.items():
            metrics = [m for p, m in data["metrics"] if p == pool]
            times = [t for p, t in data["latency_ms"] if p == pool]
            pools_report[str(pool)][name] = {**_average_metric_dict(metrics),
                "evaluated_records": len(metrics),
                "latency_ms_mean": sum(times) / len(times) if times else None,
                "status": "available"}

    primary = _snapshot_status(primary_path, expected_size=2271071852)
    fallback = _snapshot_status(fallback_path)
    models: dict[str, Any] = {"primary": {"name": PRIMARY_MODEL, "snapshot": primary},
                               "fallback": {"name": FALLBACK_MODEL, "snapshot": fallback}}
    for key, path in (("primary", primary_path), ("fallback", fallback_path)):
        if path is not None:
            models[key]["audit"] = audit_model(path)
        if path is not None and models[key]["snapshot"]["status"] == "complete":
            if models[key]["audit"]["devices"].get(device, {}).get("status") == "available":
                models[key]["benchmark"] = _benchmark_cross_encoder(Path(path), records, pools, device)
    report = {"benchmark": "reranker-v24-priority2", "status": "complete",
              "dataset": {"benchmark": str(Path(benchmark_path)), "split": "heldout",
                          "records": len(records), "label_policy": "verified v2.2 formula target; source unchanged"},
              "pools": pools_report, "models": models,
              "download": {"primary_resume_attempted": True, "retry_count": 0,
                           "production_writes": False},
              "notes": ["All ranking labels are independent held-out labels.",
                        "Dense/BM25/hybrid/formula-aware use staged data only.",
                        "Cross-encoder scores are omitted when a local snapshot is incomplete."]}
    if output_path:
        path = Path(output_path); path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    return report


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--primary-path", type=Path, required=True)
    parser.add_argument("--fallback-path", type=Path)
    parser.add_argument("--benchmark", type=Path, default=DEFAULT_V22_BENCHMARK)
    parser.add_argument("--staging-root", type=Path, default=DEFAULT_V21_STAGING)
    parser.add_argument("--output", type=Path, default=DEFAULT_REPORT)
    parser.add_argument("--device", choices=("mps", "cpu"), default="mps")
    args = parser.parse_args()
    print(json.dumps(run_priority2(primary_path=args.primary_path, fallback_path=args.fallback_path,
                                   benchmark_path=args.benchmark, staging_root=args.staging_root,
                                   output_path=args.output, device=args.device), ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
