import json
import sys
import unittest
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from tools.evaluate_formula_retrieval import build_cases, load_json, make_queries, verify_ground_truth


class FormulaEvaluationV22Tests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.benchmark = load_json(PROJECT_ROOT / "data/benchmarks/formula_benchmark_v22.json")
        cls.source = load_json(PROJECT_ROOT / cls.benchmark["source"])
        cls.chunk_path = PROJECT_ROOT / "data/staging_v21/processed" / cls.benchmark["document"] / "chunks.json"

    def test_benchmark_is_bilingual_and_covers_all_case_types(self):
        cases = build_cases(self.benchmark)
        self.assertEqual(len(self.benchmark["formulas"]), 9)
        self.assertEqual(len(cases), 9 * 7 * 2)
        self.assertEqual({case["language"] for case in cases}, {"en", "fa"})
        for formula_index in range(9):
            self.assertEqual({case["case_type"] for case in cases if case["formula_index"] == formula_index}, set(self.benchmark["case_types"]))
            self.assertEqual(len({case["query"] for case in cases if case["formula_index"] == formula_index}), 14)

    def test_queries_do_not_use_the_target_formula_as_the_primary_query(self):
        cases = build_cases(self.benchmark)
        equations = [block["content"] for page in self.source["pages"] for block in page.get("blocks", []) if block.get("type") == "equation"]
        for case in cases:
            self.assertNotIn(equations[case["formula_index"]], case["query"])

    def test_verified_ground_truth_matches_structured_content_and_staging(self):
        if not self.chunk_path.is_file():
            self.skipTest("Existing staging artifacts are absent")
        chunks = json.loads(self.chunk_path.read_text(encoding="utf-8"))["chunks"]
        targets = verify_ground_truth(self.benchmark, self.source, chunks)
        self.assertEqual(len(targets), 9)
        self.assertEqual([target["page"] for target in targets], [30, 31, 31, 31, 31, 31, 32, 32, 46])
        self.assertEqual(len({target["chunk_id"] for target in targets}), 9)

    def test_ground_truth_rejects_a_wrong_staging_page(self):
        if not self.chunk_path.is_file():
            self.skipTest("Existing staging artifacts are absent")
        chunks = json.loads(self.chunk_path.read_text(encoding="utf-8"))["chunks"]
        next(chunk for chunk in chunks if chunk.get("content_type") == "formula")["metadata"]["page_start"] += 1
        with self.assertRaises(ValueError):
            verify_ground_truth(self.benchmark, self.source, chunks)

    def test_query_case_types_are_explicit(self):
        spec = self.benchmark["formulas"][0]
        queries = make_queries(spec)
        self.assertEqual([q["case_type"] for q in queries], [case for kind in self.benchmark["case_types"] for case in (kind, kind)])


if __name__ == "__main__":
    unittest.main()
