import json
import unittest
from pathlib import Path
from unittest.mock import Mock

from tools.benchmark_v23_tasks05_06 import formula_scores, inventory, normalize_latex, structure


class V23Tasks0506Tests(unittest.TestCase):
    def test_normalized_equivalence_is_conservative_and_explicit(self):
        self.assertEqual(normalize_latex(r"x = \\frac {a}{b}"), normalize_latex(r"x=\\frac{a}{b}"))
        self.assertNotEqual(normalize_latex("a+b"), normalize_latex("b+a"))

    def test_formula_scores_record_requested_dimensions(self):
        expected = r"x_1 = \\frac{a^2}{b}"
        scores = formula_scores(expected, expected, structure(expected))
        for key in ("exact_latex", "equivalent_normalized", "symbol_accuracy", "subscript", "superscript", "fraction", "matrix", "uncertain"):
            self.assertIn(key, scores)
        self.assertTrue(scores["exact_latex"])
        self.assertTrue(scores["structure_exact"])

    def test_inventory_checks_qwen3_vl_first_without_pull(self):
        client = Mock()
        client.list.return_value = {"models": [{"name": "qwen2.5vl:7b"}, {"name": "qwen3:8b"}]}
        def show(tag):
            if tag == "qwen3-vl:8b":
                raise RuntimeError("model not found")
            if tag == "qwen2.5vl:7b":
                return {"capabilities": ["completion", "vision"], "details": {"families": ["qwen25vl"]}}
            return {"capabilities": ["completion", "thinking"], "details": {"families": ["qwen3"]}}
        client.show.side_effect = show
        result = inventory(client)
        self.assertEqual(result["candidate_checked_first"]["tag"], "qwen3-vl:8b")
        self.assertFalse(result["candidate_checked_first"]["show_ok"])
        self.assertEqual(result["analysis_candidates"], ["qwen2.5vl:7b"])
        self.assertFalse(any(call.args == ("pull", "qwen3-vl:8b") for call in client.method_calls))

    def test_existing_ground_truth_is_still_nine_and_images_exist(self):
        root = Path(__file__).resolve().parents[1]
        dataset = json.loads((root / "data/staging_phase03/math_ocr/ground_truth.json").read_text())
        self.assertEqual(len(dataset["cases"]), 9)
        self.assertTrue(all((root / case["image_path"]).is_file() for case in dataset["cases"]))


if __name__ == "__main__":
    unittest.main()
