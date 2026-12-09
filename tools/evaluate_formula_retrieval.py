"""Evaluate the independent v22 Business Analytics formula benchmark.

The benchmark uses natural-language English and Persian questions. Ground truth
is never copied from a chunk: the evaluator joins the benchmark ordinal to the
existing structured source, then verifies the corresponding staged chunk.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import sys
import time
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

BENCHMARK_PATH = PROJECT_ROOT / "data/benchmarks/formula_benchmark_v22.json"
DEFAULT_STAGING = PROJECT_ROOT / "data/staging_v21"
DEFAULT_DOCUMENT = "Key_Business_Analytics_The_60+_Tools_Every_Manager_Needs_to_Turn"
OLLAMA_MODEL = os.getenv("MCP_OLLAMA_MODEL", "qwen2.5vl:7b")


def load_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def make_queries(spec: dict[str, Any]) -> list[dict[str, str]]:
    """Expand one formula spec into independent bilingual natural-language cases."""
    en = spec["name_en"]
    fa = spec["name_fa"]
    te = spec["topic_en"]
    tf = spec["topic_fa"]
    we = spec["wrong_en"]
    wf = spec["wrong_fa"]
    pairs = {
        "name": (f"In Business Analytics, where is the source treatment of {en} located?", f"در کتاب تحلیل کسب‌وکار، توضیح منبع درباره «{fa}» کجاست؟"),
        "indirect": (f"Which source equation supports analyzing {te} without naming the equation itself?", f"کدام معادله منبع برای تحلیل «{tf}» به کار می‌رود، بدون اینکه نام معادله را بگویم؟"),
        "calculation": (f"For {te}, which documented equation should I use to check the calculation?", f"برای «{tf}»، برای بررسی محاسبه باید از کدام معادله مستند استفاده کنم؟"),
        "assumption": (f"What source formula is relevant, and what assumptions should I keep in mind, for {te}?", f"برای «{tf}» کدام فرمول منبع مرتبط است و چه فرض‌هایی را باید در نظر بگیرم؟"),
        "variable": (f"In the source, which equation defines the variables needed for {te}?", f"در منبع، کدام معادله متغیرهای لازم برای «{tf}» را مشخص می‌کند؟"),
        "distinguishing": (f"How can I distinguish the source formula for {te} from nearby business-analysis formulas?", f"چگونه فرمول منبع برای «{tf}» را از فرمول‌های نزدیک تحلیل کسب‌وکار تشخیص دهم؟"),
        "incorrect_formula": (f"A colleague suggests: {we}. Which documented source formula should replace that suggestion for {te}?", f"همکارم پیشنهاد می‌کند: «{wf}». برای «{tf}» کدام فرمول مستند منبع باید جایگزین آن شود؟"),
    }
    return [{"case_type": kind, "language": lang, "query": query}
            for kind, (en_query, fa_query) in pairs.items()
            for lang, query in (("en", en_query), ("fa", fa_query))]


def build_cases(benchmark: dict[str, Any]) -> list[dict[str, Any]]:
    cases = []
    for spec in benchmark["formulas"]:
        for item in make_queries(spec):
            cases.append({**item, "formula_index": spec["formula_index"],
                          "case_id": f"f{spec['formula_index']:02d}-{item['case_type']}-{item['language']}"})
    return cases


def _norm_formula(value: str) -> str:
    return re.sub(r"\s+", " ", value or "").strip()


def verify_ground_truth(benchmark: dict[str, Any], source: dict[str, Any], chunks: list[dict[str, Any]]) -> list[dict[str, Any]]:
    equations = [block for page in source["pages"] for block in page.get("blocks", []) if block.get("type") == "equation"]
    formula_chunks = {c["metadata"].get("formula_index"): c for c in chunks if c.get("content_type") == "formula"}
    if len(equations) != len(benchmark["formulas"]):
        raise ValueError(f"Expected {len(benchmark['formulas'])} source equations, found {len(equations)}")
    targets = []
    for spec in benchmark["formulas"]:
        index = spec["formula_index"]
        source_block = equations[index]
        source_page = next(page["page_idx"] + 1 for page in source["pages"] if source_block in page.get("blocks", []))
        chunk = formula_chunks.get(index)
        if chunk is None or _norm_formula(chunk["metadata"].get("formula")) != _norm_formula(source_block["content"]):
            raise ValueError(f"Staging formula mismatch at index {index}")
        if chunk["metadata"].get("page_start") != source_page:
            raise ValueError(f"Staging page mismatch at index {index}")
        targets.append({"formula_index": index, "formula": source_block["content"], "page": source_page,
                        "chunk_id": chunk["chunk_id"], "document": benchmark["document"]})
    return targets


def evaluate_retrieval(cases: list[dict[str, Any]], targets: list[dict[str, Any]], embedding_manager: Any,
                       qdrant: Any, *, mode: str = "dense") -> dict[str, Any]:
    if mode not in {"dense", "hybrid_formula_aware"}:
        raise ValueError("mode must be dense or hybrid_formula_aware")
    from intelligence.retriever import Retriever
    retriever = Retriever(qdrant_manager=qdrant, top_k=5)
    by_index = {target["formula_index"]: target for target in targets}
    rows = []
    vectors = embedding_manager.model.encode([case["query"] for case in cases], batch_size=16,
                                              show_progress_bar=True, normalize_embeddings=True,
                                              convert_to_numpy=True)
    for case, vector in zip(cases, vectors):
        target = by_index[case["formula_index"]]
        query_vector = vector.tolist()
        if mode == "dense":
            hits = qdrant.search(query_vector, limit=5)
            ranked = [hit["payload"] for hit in hits]
        else:
            ranked = [dict(item, score=item.get("score", 0.0))
                      for item in retriever.retrieve_hybrid(case["query"], query_vector, limit=5, candidate_pool=30)]
        ranks = [rank for rank, payload in enumerate(ranked, 1) if payload.get("chunk_id") == target["chunk_id"]]
        rank = ranks[0] if ranks else None
        top = ranked[0] if ranked else {}
        rows.append({**case, "target": target, "rank": rank, "top5_chunk_ids": [p.get("chunk_id") for p in ranked],
                     "top1_citation_correct": bool(top.get("metadata", {}).get("document") == target["document"] and top.get("metadata", {}).get("page_start") == target["page"]),
                     "top1_formula_preserved": bool(top.get("chunk_id") == target["chunk_id"] and _norm_formula(top.get("metadata", {}).get("formula", "")) == _norm_formula(target["formula"]))})
    n = len(rows)
    return {"mode": mode, "cases": rows, "metrics": {
        "case_count": n,
        "recall_at_1": sum(r["rank"] == 1 for r in rows) / n if n else None,
        "recall_at_5": sum(r["rank"] is not None and r["rank"] <= 5 for r in rows) / n if n else None,
        "mrr": sum(1 / r["rank"] if r["rank"] else 0 for r in rows) / n if n else None,
        "citation_accuracy_at_1": sum(r["top1_citation_correct"] for r in rows) / n if n else None,
        "formula_preservation_at_1": sum(r["top1_formula_preserved"] for r in rows) / n if n else None,
    }}


def run_ollama_subset(rows: list[dict[str, Any]], limit: int, model: str) -> dict[str, Any]:
    import ollama
    client = ollama.Client(host=os.getenv("MCP_OLLAMA_HOST", "http://127.0.0.1:11434"),
                           timeout=float(os.getenv("OLLAMA_TIMEOUT_SECONDS", "30")))
    selected = rows[:max(0, limit)]
    answers = []
    for row in selected:
        context = f"Document: {row['target']['document']}\nPage: {row['target']['page']}\nFormula: {row['target']['formula']}"
        prompt = ("Answer using only this context. State the source page and reproduce the formula exactly when relevant. "
                  f"Question: {row['query']}\nContext:\n{context}")
        started = time.perf_counter()
        try:
            response = client.chat(model=model, messages=[{"role": "user", "content": prompt}])
            answer = response.message.content or ""
            answers.append({"case_id": row["case_id"], "available": True, "latency_seconds": round(time.perf_counter() - started, 3),
                            "citation_correct": str(row["target"]["page"]) in answer and row["target"]["document"] in answer,
                            "formula_preserved": _norm_formula(row["target"]["formula"]) in _norm_formula(answer), "response": answer})
        except Exception as error:
            answers.append({"case_id": row["case_id"], "available": False, "error_type": type(error).__name__, "error": str(error)})
    available = [a for a in answers if a.get("available")]
    return {"model": model, "requested": len(selected), "answers": answers,
            "metrics": {"available_count": len(available), "citation_accuracy": sum(a["citation_correct"] for a in available) / len(available) if available else None,
                        "formula_preservation": sum(a["formula_preserved"] for a in available) / len(available) if available else None}}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--staging-root", type=Path, default=DEFAULT_STAGING)
    parser.add_argument("--output", type=Path, default=DEFAULT_STAGING / "evaluations/formula_evaluation_v22.json")
    parser.add_argument("--ollama-subset", type=int, default=18)
    parser.add_argument("--ollama-model", default=OLLAMA_MODEL)
    parser.add_argument("--heldout", type=Path, help="Optional JSON benchmark with the same formulas/case schema")
    args = parser.parse_args()
    benchmark = load_json(BENCHMARK_PATH)
    source = load_json(PROJECT_ROOT / benchmark["source"])
    chunks = load_json(args.staging_root / "processed" / benchmark["document"] / "chunks.json")["chunks"]
    targets = verify_ground_truth(benchmark, source, chunks)
    from intelligence.embedding_manager import EmbeddingManager
    from vector_store.qdrant_manager import QdrantManager
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
    manager = EmbeddingManager(model_name="BAAI/bge-m3", batch_size=16)
    qdrant = QdrantManager(storage_path=args.staging_root / "vector_db", collection_name="pdf_knowledge_base_staging", vector_size=manager.dimension)
    try:
        cases = build_cases(benchmark)
        dense = evaluate_retrieval(cases, targets, manager, qdrant, mode="dense")
        hybrid = evaluate_retrieval(cases, targets, manager, qdrant, mode="hybrid_formula_aware")
        heldout = {"status": "not_available"}
        if args.heldout and args.heldout.is_file():
            heldout_benchmark = load_json(args.heldout)
            heldout_source = load_json(PROJECT_ROOT / heldout_benchmark["source"])
            heldout_chunks = load_json(args.staging_root / "processed" / heldout_benchmark["document"] / "chunks.json")["chunks"]
            heldout_targets = verify_ground_truth(heldout_benchmark, heldout_source, heldout_chunks)
            heldout_cases = build_cases(heldout_benchmark)
            heldout = {"status": "complete",
                       "dense": evaluate_retrieval(heldout_cases, heldout_targets, manager, qdrant, mode="dense")["metrics"],
                       "hybrid_formula_aware": evaluate_retrieval(heldout_cases, heldout_targets, manager, qdrant, mode="hybrid_formula_aware")["metrics"]}
        retrieval = {"baseline_dense": dense, "after_hybrid_formula_aware": hybrid}
    finally:
        qdrant.close()
    report = {"benchmark": benchmark["benchmark"], "ground_truth": targets, "retrieval": retrieval,
              "heldout": heldout,
              "ollama": run_ollama_subset(hybrid["cases"], args.ollama_subset, args.ollama_model) if args.ollama_subset else {"status": "not_requested"},
              "notes": ["Retrieval uses real BGE-M3 embeddings and the existing staging Qdrant collection.",
                        "Baseline is dense-only; after is hybrid formula-aware with deterministic metadata channels.",
                        "Generated aliases/descriptions are retrieval aids and are not source formula content.",
                        "Ollama metrics are unavailable when the local model/server cannot answer; no unavailable run is converted to a score."]}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({"output": str(args.output),
                      "before_dense": dense["metrics"],
                      "after_hybrid_formula_aware": hybrid["metrics"],
                      "heldout": heldout,
                      "ollama": report["ollama"]["metrics"] if "metrics" in report["ollama"] else report["ollama"]}, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
