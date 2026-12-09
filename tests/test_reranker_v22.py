import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import MagicMock, Mock, patch

from intelligence.reranker import LocalReranker
from tools.benchmark_reranker import run_benchmark


class RerankerV22Tests(unittest.TestCase):
    def test_mps_request_falls_back_to_cpu_when_unavailable(self):
        with patch("intelligence.reranker._mps_available", return_value=False):
            reranker = LocalReranker().configure(enabled=True, device="mps")
        self.assertEqual(reranker.device, "cpu")
        self.assertEqual(reranker.requested_device, "mps")
        self.assertFalse(reranker.loaded)

    def test_injected_model_is_lazy_lifecycle_safe_and_does_not_mutate_input(self):
        model = Mock()
        model.predict.return_value = [0.1, 4.0]
        candidates = [{"id": "a", "content": "a"}, {"id": "b", "content": "b"}]
        reranker = LocalReranker(model).configure(batch_size=2, candidate_pool=2)
        result = reranker.rerank("q", candidates, final_k=2)
        self.assertEqual([row["id"] for row in result], ["b", "a"])
        self.assertNotIn("rerank_score", candidates[0])
        reranker.close()
        self.assertIsNone(reranker.model)

    def test_benchmark_is_honest_without_independent_dataset(self):
        with tempfile.TemporaryDirectory() as directory:
            report = run_benchmark(Path(directory) / "missing.jsonl")
        self.assertEqual(report["status"], "unavailable")
        self.assertIsNone(report["metrics"])

    def test_benchmark_reports_dense_hybrid_and_reranked_metrics(self):
        records = [{
            "query": "natural query",
            "relevant_ids": ["good"],
            "dense": ["bad", "good"],
            "hybrid": ["good", "bad"],
            "candidates": [{"id": "good", "content": "answer"}, {"id": "bad", "content": "noise"}],
        }]
        with tempfile.TemporaryDirectory() as directory:
            dataset = Path(directory) / "queries.json"
            dataset.write_text(json.dumps(records), encoding="utf-8")
            model = MagicMock()
            model.predict.return_value = [2.0, 1.0]
            with patch("tools.benchmark_reranker.LocalReranker", return_value=model):
                # The production class is tested above; this isolates benchmark
                # metric aggregation from model loading.
                model.configure.return_value = model
                model.__enter__.return_value = model
                model.rerank.return_value = [
                    {"id": "good", "rerank_status": "available"},
                    {"id": "bad", "rerank_status": "available"},
                ]
                report = run_benchmark(dataset)
        self.assertEqual(report["status"], "complete")
        self.assertEqual(set(report["metrics"]), {"dense", "hybrid", "reranked"})
        self.assertEqual(report["metrics"]["dense"]["evaluated_records"], 1)
        self.assertEqual(report["metrics"]["hybrid"]["mrr"], 1.0)


if __name__ == "__main__":
    unittest.main()
