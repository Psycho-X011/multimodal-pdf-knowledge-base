"""Benchmark supplied dense/hybrid rankings and optional local reranking.

This tool never fabricates a corpus or relevance labels.  It accepts JSON or
JSONL records shaped like::

    {"query": "...", "relevant_ids": ["d1"],
     "dense": ["d2", "d1"], "hybrid": ["d1", "d2"],
     "candidates": [{"id": "d1", "content": "..."}]}

The dataset is intentionally independent of the production RAG pipeline.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import sys
import time
import math
from pathlib import Path
from typing import Any, Iterable

# Support both ``python -m tools.benchmark_reranker`` and direct execution.
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from intelligence.reranker import DEFAULT_MODEL, LocalReranker


DEFAULT_DATASET_PATHS = (
    Path("data/benchmark/reranker_queries.jsonl"),
    Path("data/benchmark/reranker_queries.json"),
    Path("data/reranker_queries.jsonl"),
)
PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_V22_BENCHMARK = PROJECT_ROOT / "data/benchmarks/formula_benchmark_v22.json"
DEFAULT_V21_STAGING = PROJECT_ROOT / "data/staging_v21"
DEFAULT_V23_REPORT = PROJECT_ROOT / "data/staging_phase03/reports/reranker_v23_report.json"


def _read_records(path: Path) -> list[dict[str, Any]]:
    if path.suffix.lower() == ".csv":
        with path.open(newline="", encoding="utf-8") as handle:
            return list(csv.DictReader(handle))
    text = path.read_text(encoding="utf-8")
    if path.suffix.lower() == ".jsonl":
        return [json.loads(line) for line in text.splitlines() if line.strip()]
    value = json.loads(text)
    return value if isinstance(value, list) else value.get("records", [])


def find_dataset(path: str | Path | None = None) -> Path | None:
    if path is not None:
        candidate = Path(path)
        return candidate if candidate.is_file() else None
    return next((candidate for candidate in DEFAULT_DATASET_PATHS if candidate.is_file()), None)


def _ids(ranking: Iterable[Any]) -> list[str]:
    return [str(item.get("id")) if isinstance(item, dict) else str(item) for item in ranking]


def _metric(ranking: Iterable[Any], relevant: set[str], k: int) -> dict[str, float | None]:
    ids = _ids(ranking)[:k]
    hits = [item_id in relevant for item_id in ids]
    hit_count = sum(hits)
    precision = hit_count / k if k else None
    recall = hit_count / len(relevant) if relevant else None
    reciprocal_rank = next((1.0 / (index + 1) for index, hit in enumerate(hits) if hit), 0.0)
    dcg = sum((1.0 / __import__("math").log2(index + 2)) for index, hit in enumerate(hits) if hit)
    ideal_hits = min(len(relevant), k)
    idcg = sum(1.0 / __import__("math").log2(index + 2) for index in range(ideal_hits))
    return {
        "recall": recall,
        "precision": precision,
        "mrr": reciprocal_rank,
        "ndcg": dcg / idcg if idcg else None,
    }


def _metrics_at(ranking: list[dict[str, Any]], relevant_grades: dict[str, int]) -> dict[str, float | None]:
    """Compute graded metrics from an explicit ranking without changing labels."""
    ids = [str(item.get("id", item.get("chunk_id"))) for item in ranking]
    relevant = {key for key, grade in relevant_grades.items() if grade > 0}
    result: dict[str, float | None] = {}
    for k in (1, 5, 10):
        top = ids[:k]
        result[f"recall_at_{k}"] = (1.0 if any(x in relevant for x in top) else 0.0) if relevant else None
        result[f"ndcg_at_{k}"] = _ndcg(top, relevant_grades, k)
    result["mrr"] = next((1.0 / (i + 1) for i, x in enumerate(ids) if x in relevant), 0.0) if relevant else None
    return result


def _ndcg(ids: list[str], grades: dict[str, int], k: int) -> float | None:
    observed = sum((2 ** grades.get(item, 0) - 1) / math.log2(index + 2)
                   for index, item in enumerate(ids[:k]))
    ideal = sorted(grades.values(), reverse=True)[:k]
    normalizer = sum((2 ** grade - 1) / math.log2(index + 2)
                     for index, grade in enumerate(ideal))
    return observed / normalizer if normalizer else None


def build_v23_records(benchmark_path: str | Path = DEFAULT_V22_BENCHMARK,
                      staging_root: str | Path = DEFAULT_V21_STAGING) -> list[dict[str, Any]]:
    """Build independent records from the verified v22 natural-language labels.

    The v22 file is read-only input.  Formula groups 0, 3 and 6 are held out;
    no query from those groups is used as a training or tuning signal.
    """
    from tools.evaluate_formula_retrieval import build_cases, load_json, verify_ground_truth

    benchmark = load_json(Path(benchmark_path))
    source = load_json(PROJECT_ROOT / benchmark["source"])
    document = benchmark["document"]
    chunk_path = Path(staging_root) / "processed" / document / "chunks.json"
    chunks = load_json(chunk_path)["chunks"]
    targets = verify_ground_truth(benchmark, source, chunks)
    target_by_formula = {row["formula_index"]: row for row in targets}
    heldout = {0, 3, 6}
    cases = build_cases(benchmark)
    records = []
    for case in cases:
        target = target_by_formula[case["formula_index"]]
        records.append({
            "query_id": case["case_id"], "query": case["query"],
            "formula_index": case["formula_index"],
            "split": "heldout" if case["formula_index"] in heldout else "development",
            "relevant": {target["chunk_id"]: 3},
            "candidates": [{"id": c["chunk_id"], "content": c["content"],
                            "embedding": c.get("embedding", [])} for c in chunks],
        })
    return records


def _rank_dense(query_vector: list[float], candidates: list[dict[str, Any]]) -> list[dict[str, Any]]:
    norm = math.sqrt(sum(x * x for x in query_vector)) or 1.0
    scored = []
    for item in candidates:
        vector = item.get("embedding", [])
        denom = math.sqrt(sum(x * x for x in vector)) or 1.0
        score = sum(a * b for a, b in zip(query_vector, vector)) / (norm * denom)
        scored.append((score, item))
    return [dict(item, dense_score=score) for score, item in sorted(scored, key=lambda x: x[0], reverse=True)]


def _terms(text: str) -> list[str]:
    import re
    return re.findall(r"\\[a-z]+|[^\W_]+|[=^_+\-/*]", text.casefold())


def _rank_bm25(query: str, candidates: list[dict[str, Any]]) -> list[dict[str, Any]]:
    docs = [_terms(item.get("content", "")) for item in candidates]
    lengths = [len(doc) for doc in docs]
    average = sum(lengths) / len(lengths) if lengths else 1.0
    query_terms = set(_terms(query))
    document_frequency = {term: sum(term in doc for doc in docs) for term in query_terms}
    scored = []
    for item, doc, length in zip(candidates, docs, lengths):
        score = 0.0
        for term in query_terms:
            tf = doc.count(term)
            if tf:
                idf = math.log1p((len(docs) - document_frequency[term] + 0.5) /
                                 (document_frequency[term] + 0.5))
                score += idf * tf * 2.5 / (tf + 1.5 * (0.25 + 0.75 * length / (average or 1.0)))
        scored.append((score, item))
    return [dict(item, bm25_score=score) for score, item in sorted(scored, key=lambda x: x[0], reverse=True)]


def _rank_hybrid(dense: list[dict[str, Any]], bm25: list[dict[str, Any]], pool: int) -> list[dict[str, Any]]:
    by_id = {item["id"]: dict(item, fusion_score=0.0) for item in dense[:pool]}
    for rank, item in enumerate(dense[:pool], 1): by_id[item["id"]]["fusion_score"] += 1 / (60 + rank)
    for rank, item in enumerate(bm25[:pool], 1):
        by_id.setdefault(item["id"], dict(item, fusion_score=0.0))["fusion_score"] += 1 / (60 + rank)
    return sorted(by_id.values(), key=lambda item: item["fusion_score"], reverse=True)


def run_independent_benchmark(*, model_path: str | Path, staging_root: str | Path = DEFAULT_V21_STAGING,
                              benchmark_path: str | Path = DEFAULT_V22_BENCHMARK,
                              output_path: str | Path | None = DEFAULT_V23_REPORT,
                              device: str = "mps", pools: tuple[int, ...] = (20, 30, 50)) -> dict[str, Any]:
    """Benchmark dense, BM25, hybrid and real CrossEncoder on held-out labels."""
    model_path = Path(model_path)
    records = build_v23_records(benchmark_path, staging_root)
    model_files = {"config.json", "model.safetensors", "tokenizer.json"}
    missing_model_files = sorted(name for name in model_files if not (model_path / name).is_file())
    if missing_model_files:
        return _write_report({
            "benchmark": "reranker-v23", "status": "unavailable", "records": len(records),
            "source_benchmark": str(Path(benchmark_path)), "split": "heldout",
            "model": {"name": str(model_path), "status": "unavailable",
                      "reason": "local_snapshot_incomplete", "missing_files": missing_model_files},
            "metrics": None,
            "note": "No ranking metric was produced because the authorized local model snapshot was incomplete.",
        }, output_path)
    heldout = [row for row in records if row["split"] == "heldout"]
    from sentence_transformers import SentenceTransformer
    encoder = SentenceTransformer("BAAI/bge-m3", device="mps" if device == "mps" else "cpu", local_files_only=True)
    query_vectors = encoder.encode([row["query"] for row in heldout], normalize_embeddings=True,
                                   convert_to_numpy=True, show_progress_bar=False)
    output: dict[str, Any] = {"benchmark": "reranker-v23", "status": "complete", "records": len(heldout),
                              "source_benchmark": str(Path(benchmark_path)), "split": "heldout",
                              "label_policy": "verified formula target chunk; v22 source unchanged",
                              "model": {"name": str(model_path), "device_requested": device}, "pools": {}}
    with LocalReranker().configure(enabled=True, model_name=str(model_path), device=device,
                                   allow_download=False, batch_size=8) as reranker:
        for pool in pools:
            methods = {name: {"metrics": [], "latency_ms": [], "memory_rss_mb": []}
                       for name in ("dense", "bm25", "hybrid", "reranked")}
            for row, vector in zip(heldout, query_vectors):
                candidates = row["candidates"]
                dense = _rank_dense(vector.tolist(), candidates)
                bm25 = _rank_bm25(row["query"], candidates)
                hybrid = _rank_hybrid(dense, bm25, pool)
                rankings = {"dense": dense[:pool], "bm25": bm25[:pool], "hybrid": hybrid[:pool]}
                for name, ranking in rankings.items():
                    started = time.perf_counter(); metrics = _metrics_at(ranking, row["relevant"])
                    elapsed = (time.perf_counter() - started) * 1000
                    methods[name]["metrics"].append(metrics); methods[name]["latency_ms"].append(elapsed)
                    if (rss := _rss_mb()) is not None: methods[name]["memory_rss_mb"].append(rss)
                started = time.perf_counter()
                reranked = reranker.rerank(row["query"], hybrid[:pool], final_k=min(10, pool))
                elapsed = (time.perf_counter() - started) * 1000
                if reranked and reranked[0].get("rerank_status") == "available":
                    methods["reranked"]["metrics"].append(_metrics_at(reranked, row["relevant"]))
                methods["reranked"]["latency_ms"].append(elapsed)
                if (rss := _rss_mb()) is not None: methods["reranked"]["memory_rss_mb"].append(rss)
            output["pools"][str(pool)] = {name: {**_average_metric_dict(data["metrics"]),
                "latency_ms_mean": sum(data["latency_ms"]) / len(data["latency_ms"]),
                "memory_rss_delta_mb": (max(data["memory_rss_mb"]) - min(data["memory_rss_mb"])) if data["memory_rss_mb"] else None,
                "evaluated_records": len(data["metrics"]), "status": "available" if name != "reranked" or data["metrics"] else "unavailable"}
                for name, data in methods.items()}
        output["model"].update({"status": "available" if reranker.loaded else "unavailable",
                                "runtime_device": reranker.device, "reason": reranker.unavailable_reason})
    return _write_report(output, output_path)


def _average_metric_dict(metrics: list[dict[str, float | None]]) -> dict[str, float | None]:
    keys = ("recall_at_1", "recall_at_5", "recall_at_10", "mrr", "ndcg_at_1", "ndcg_at_5", "ndcg_at_10")
    return {key: (sum(float(row[key]) for row in metrics if row[key] is not None) /
                  len([row for row in metrics if row[key] is not None])) if any(row[key] is not None for row in metrics) else None
            for key in keys}


def _average(metrics: list[dict[str, float | None]]) -> dict[str, float | None]:
    result: dict[str, float | None] = {}
    for key in ("recall", "precision", "mrr", "ndcg"):
        values = [float(item[key]) for item in metrics if item[key] is not None]
        result[key] = sum(values) / len(values) if values else None
    return result


def _rss_mb() -> float | None:
    try:
        import psutil

        return psutil.Process(os.getpid()).memory_info().rss / (1024 * 1024)
    except Exception:
        return None


def run_benchmark(
    dataset_path: str | Path | None = None,
    output_path: str | Path | None = None,
    *,
    model_name: str = DEFAULT_MODEL,
    device: str = "mps",
    k: int = 10,
) -> dict[str, Any]:
    """Run the benchmark, returning an explicit unavailable report if needed."""
    dataset = find_dataset(dataset_path)
    if dataset is None:
        report = {
            "benchmark": "reranker-v22",
            "status": "unavailable",
            "reason": "independent_natural_query_dataset_not_found",
            "dataset": str(dataset_path) if dataset_path else None,
            "metrics": None,
        }
        return _write_report(report, output_path)
    try:
        records = _read_records(dataset)
        valid = [
            row for row in records
            if row.get("query") and row.get("relevant_ids") and row.get("candidates")
        ]
        if not valid:
            raise ValueError("dataset has no records with query, relevant_ids, and candidates")
    except Exception as exc:
        report = {
            "benchmark": "reranker-v22",
            "status": "unavailable",
            "reason": f"dataset_invalid:{type(exc).__name__}",
            "dataset": str(dataset),
            "metrics": None,
        }
        return _write_report(report, output_path)

    rankings: dict[str, list[dict[str, Any]]] = {"dense": [], "hybrid": [], "reranked": []}
    timings: dict[str, list[float]] = {name: [] for name in rankings}
    memory: dict[str, list[float]] = {name: [] for name in rankings}
    metric_values: dict[str, list[dict[str, float | None]]] = {name: [] for name in rankings}
    with LocalReranker().configure(
        enabled=True, model_name=model_name, device=device, allow_download=False
    ) as reranker:
        for row in valid:
            relevant = {str(item) for item in row["relevant_ids"]}
            for name in ("dense", "hybrid"):
                ranking = row.get(name, [])
                start = time.perf_counter()
                metric_values[name].append(_metric(ranking, relevant, k))
                timings[name].append(time.perf_counter() - start)
                if (rss := _rss_mb()) is not None:
                    memory[name].append(rss)
            start = time.perf_counter()
            reranked = reranker.rerank(row["query"], row["candidates"], final_k=k)
            timings["reranked"].append(time.perf_counter() - start)
            if (rss := _rss_mb()) is not None:
                memory["reranked"].append(rss)
            if reranked and reranked[0].get("rerank_status") == "available":
                metric_values["reranked"].append(_metric(reranked, relevant, k))

        model_status = "available" if reranker.loaded else "unavailable"
        model_reason = reranker.unavailable_reason

    report = {
        "benchmark": "reranker-v22",
        "status": "complete",
        "dataset": str(dataset),
        "records": len(valid),
        "k": k,
        "model": {"name": model_name, "status": model_status, "reason": model_reason},
        "metrics": {
            name: {
                **_average(metric_values[name]),
                "latency_ms": (sum(timings[name]) / len(timings[name]) * 1000),
                "memory_rss_mb": (max(memory[name]) - min(memory[name])) if memory[name] else None,
                "evaluated_records": len(metric_values[name]),
            }
            for name in rankings
        },
        "note": "Dense and hybrid rankings and relevance labels are supplied by the independent dataset; no production pipeline was used.",
    }
    return _write_report(report, output_path)


def _write_report(report: dict[str, Any], output_path: str | Path | None) -> dict[str, Any]:
    if output_path:
        path = Path(output_path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--device", choices=("mps", "cpu"), default="mps")
    parser.add_argument("--k", type=int, default=10)
    parser.add_argument("--independent-v23", action="store_true",
                        help="Run the held-out v23 benchmark from the verified v22 labels.")
    parser.add_argument("--model-path", type=Path,
                        help="Local CrossEncoder snapshot for --independent-v23.")
    parser.add_argument("--staging-root", type=Path, default=DEFAULT_V21_STAGING)
    parser.add_argument("--benchmark", type=Path, default=DEFAULT_V22_BENCHMARK)
    args = parser.parse_args()
    if args.independent_v23:
        if args.model_path is None:
            parser.error("--model-path is required with --independent-v23")
        report = run_independent_benchmark(model_path=args.model_path, staging_root=args.staging_root,
                                            benchmark_path=args.benchmark, output_path=args.output,
                                            device=args.device)
    else:
        report = run_benchmark(args.dataset, args.output, device=args.device, k=args.k)
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
