import unittest

from tools.benchmark_reranker import _metrics_at, build_v23_records


class RerankerV23Tests(unittest.TestCase):
    def test_records_come_from_verified_benchmark_and_holdout_is_grouped(self):
        records = build_v23_records()
        self.assertEqual(len(records), 126)
        self.assertEqual({row["split"] for row in records}, {"development", "heldout"})
        self.assertTrue({row["formula_index"] for row in records if row["split"] == "heldout"}.isdisjoint(
            {row["formula_index"] for row in records if row["split"] == "development"}))
        self.assertEqual(len({row["query_id"] for row in records}), len(records))
        self.assertTrue(all(len(row["candidates"]) == 609 for row in records))

    def test_metrics_include_required_cutoffs_and_graded_ndcg(self):
        metrics = _metrics_at(
            [{"id": "negative"}, {"id": "positive"}], {"positive": 3}
        )
        self.assertEqual(metrics["recall_at_1"], 0.0)
        self.assertEqual(metrics["recall_at_5"], 1.0)
        self.assertAlmostEqual(metrics["mrr"], 0.5)
        self.assertGreater(metrics["ndcg_at_5"], 0.0)


if __name__ == "__main__":
    unittest.main()
