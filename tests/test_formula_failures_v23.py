import sys
import unittest
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from tools.analyze_formula_failures_v23 import (
    BENCHMARK_PATH, EVALUATION_PATH, PDF_PATH, SOURCE_PATH, STAGING_ROOTS,
    analyze, build_heldout_cases, load_json, validate_no_leakage,
    verify_ground_truth_v23,
)


class FormulaFailuresV23Tests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.benchmark = load_json(BENCHMARK_PATH)
        cls.evaluation = load_json(EVALUATION_PATH)
        cls.source = load_json(SOURCE_PATH)
        cls.targets = verify_ground_truth_v23(cls.benchmark, cls.source, STAGING_ROOTS, PDF_PATH)

    def test_all_nine_ground_truths_are_verified_against_pdf_and_two_stagings(self):
        self.assertTrue(self.targets["all_verified"])
        self.assertEqual(self.targets["equation_count"], 9)
        self.assertEqual([t["page"] for t in self.targets["targets"]], [30, 31, 31, 31, 31, 31, 32, 32, 46])
        self.assertTrue(all(t["pdf"]["pdf_page_anchor_verified"] for t in self.targets["targets"]))
        for target in self.targets["targets"]:
            self.assertEqual(len({v["chunk_id"] for v in target["staging"].values()}), 1)

    def test_all_126_cases_are_analyzed_individually(self):
        result = analyze(self.benchmark, self.evaluation, self.source, STAGING_ROOTS[0], self.targets)
        self.assertEqual(result["metrics"]["case_count"], 126)
        self.assertEqual(result["metrics"]["failure_count"], 114)
        self.assertEqual(result["metrics"]["pass_count"], 12)
        self.assertEqual(len({row["case_id"] for row in result["cases"]}), 126)
        self.assertEqual(sum(result["failure_root_cause_counts"].values()), 114)
        self.assertTrue(all(row["ground_truth_evidence"]["pdf_page_anchor_verified"] for row in result["cases"]))

    def test_failure_classes_are_evidence_based_and_exhaustive(self):
        result = analyze(self.benchmark, self.evaluation, self.source, STAGING_ROOTS[0], self.targets)
        self.assertEqual(result["failure_root_cause_counts"], {
            "formula_confusion": 43, "off_target_context": 47,
            "context_competition": 6, "ranking_order_failure": 18,
        })
        for row in result["cases"]:
            self.assertIn(row["root_cause"], {"success", "formula_confusion", "off_target_context", "context_competition", "ranking_order_failure"})
            self.assertNotIn("embedding", row["root_cause_reason"].casefold())

    def test_heldout_is_independent_and_leakage_free(self):
        heldout = build_heldout_cases(self.benchmark)
        self.assertEqual(len(heldout), 18)
        self.assertEqual(len({row["case_id"] for row in heldout}), 18)
        result = validate_no_leakage(heldout, self.benchmark, self.source)
        self.assertTrue(result["leakage_free"])
        self.assertEqual(result["duplicate_query_count"], 0)
        self.assertEqual(result["formula_literal_copy_count"], 0)


if __name__ == "__main__":
    unittest.main()
