"""Synthetic mechanics tests for Task06; these are not production quality metrics."""
import tempfile
import unittest
from pathlib import Path

from machine_learning.ltr import RelevanceDatasetBuilder, train_ltr
from machine_learning.model_registry import ModelRegistry
from machine_learning.supervised import query_group_split


def synthetic_rows():
    rows = []
    for query_number in range(4):
        for candidate_number, grade in enumerate((3, 0)):
            rows.append({
                "task": "relevance", "query_id": f"q{query_number}",
                "candidate_id": f"c{query_number}-{candidate_number}",
                "document_id": f"d{query_number}-{candidate_number}",
                "query": f"formula {query_number}",
                "context": "formula equation" if grade else "unrelated text",
                "label": grade, "label_source": "synthetic",
            })
    return rows


class LTRV22SyntheticMechanicsTests(unittest.TestCase):
    def test_query_groups_do_not_cross_partitions(self):
        train, test = query_group_split(synthetic_rows(), test_size=0.25, seed=7)
        self.assertTrue({row["query_id"] for row in train}.isdisjoint(
            row["query_id"] for row in test
        ))

    def test_train_evaluate_and_synthetic_model_cannot_promote(self):
        rows = RelevanceDatasetBuilder().build(labels=synthetic_rows())
        model, metadata = train_ltr(rows, test_size=0.25, seed=7)
        self.assertEqual(metadata["synthetic_only"], True)
        self.assertIn("ndcg_at_10", metadata["metrics"])
        with tempfile.TemporaryDirectory() as temp_dir:
            registry = ModelRegistry(Path(temp_dir))
            registry.save("synthetic", model, metadata)
            with self.assertRaises(ValueError):
                registry.promote("synthetic")


if __name__ == "__main__":
    unittest.main()
