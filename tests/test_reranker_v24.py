import json
import tempfile
import unittest
from pathlib import Path

from tools.benchmark_reranker_v24 import (
    FALLBACK_MODEL,
    POOLS,
    _formula_aware,
    _snapshot_status,
    build_v24_records,
)


class RerankerV24Priority2Tests(unittest.TestCase):
    def test_records_have_independent_labels_and_staged_embeddings(self):
        records = build_v24_records()
        self.assertEqual(len(records), 42)
        self.assertTrue(all(row["split"] == "heldout" for row in records))
        self.assertTrue(all(row["relevant"] for row in records))
        self.assertTrue(all(row["candidates"][0]["embedding"] for row in records))
        self.assertTrue(all("metadata" in row["candidates"][0] for row in records))

    def test_formula_aware_is_a_separate_deterministic_channel(self):
        hybrid = [
            {"id": "text", "content": "ordinary text", "content_type": "text", "fusion_score": 1.0},
            {"id": "formula", "content": "r = cov(x,y) / (sigma_x sigma_y)",
             "content_type": "formula", "metadata": {"formula": "r = cov(x,y) / (sigma_x sigma_y)"},
             "fusion_score": 0.99},
        ]
        ranked = _formula_aware("r cov x y", hybrid, 2)
        self.assertEqual(ranked[0]["id"], "formula")
        self.assertIn("formula_aware_score", ranked[0])

    def test_snapshot_status_does_not_accept_partial_weights(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            for name in ("config.json", "tokenizer.json"):
                (root / name).write_text("{}", encoding="utf-8")
            status = _snapshot_status(root, expected_size=2271071852)
            self.assertEqual(status["status"], "incomplete")
            self.assertIn("model.safetensors", status["missing_files"])

    def test_fallback_identity_is_explicit(self):
        self.assertEqual(FALLBACK_MODEL, "cross-encoder/ms-marco-MiniLM-L-6-v2")
        self.assertEqual(POOLS, (20, 30, 50))


if __name__ == "__main__":
    unittest.main()
