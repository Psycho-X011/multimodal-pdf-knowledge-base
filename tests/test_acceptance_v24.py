import unittest

from tools.acceptance_v24 import evaluate_rankings, generate_cases, validate_independence, verify_targets


class AcceptanceV24Tests(unittest.TestCase):
    def setUp(self):
        self.benchmark = {"formulas": [{"formula_index": 0, "topic_en": "linear association",
                                         "topic_fa": "ارتباط خطی"},
                                        {"formula_index": 1, "topic_en": "paired observations",
                                         "topic_fa": "مشاهدات جفت‌شده"}]}
        self.source = {"pages": [{"page_idx": 0, "blocks": [{"type": "equation", "content": "x = y"}]},
                                  {"page_idx": 1, "blocks": [{"type": "equation", "content": "a = b"}]}]}
        self.chunks = [{"chunk_id": "f0", "content_type": "formula",
                        "metadata": {"formula_index": 0, "formula": "x = y", "page_start": 1,
                                     "document": "book"}},
                       {"chunk_id": "f1", "content_type": "formula",
                        "metadata": {"formula_index": 1, "formula": "a = b", "page_start": 2,
                                     "document": "book"}}]

    def test_generated_set_is_independent_and_formula_free(self):
        cases = generate_cases(self.benchmark)
        result = validate_independence(cases, self.benchmark, self.source)
        self.assertTrue(result["independent"])
        self.assertEqual(len(cases), 12)
        self.assertFalse(any(query in {"x = y", "a = b"} for query in (row["query"] for row in cases)))

    def test_targets_are_source_and_staging_verified(self):
        cases = generate_cases(self.benchmark)
        targets = verify_targets(cases, self.benchmark, self.source, self.chunks)
        self.assertEqual(targets[0]["chunk_id"], "f0")
        self.assertEqual(targets[1]["page"], 2)

    def test_evaluator_checks_rank_and_original_formula_preservation(self):
        cases = generate_cases(self.benchmark)
        targets = verify_targets(cases, self.benchmark, self.source, self.chunks)
        rankings = {case["case_id"]: [{"chunk_id": "f0", "metadata": self.chunks[0]["metadata"]}]
                    if case["formula_index"] == 0 else
                    [{"chunk_id": "wrong", "metadata": {"document": "book", "page_start": 2}}]
                    for case in cases}
        metrics = evaluate_rankings(cases, targets, rankings)
        self.assertEqual(metrics["recall_at_1"], 0.5)
        self.assertEqual(metrics["formula_preservation_at_1"], 0.5)


if __name__ == "__main__":
    unittest.main()
