import json
import unittest
from pathlib import Path
from unittest.mock import patch

from extraction.math_ocr import MODEL, MathOCR
from tools.evaluate_math_ocr import score_prediction, structure_fields


ROOT = Path(__file__).resolve().parents[1]
DATASET = ROOT / "data/staging_phase03/math_ocr/ground_truth.json"


class MathOCRV22Tests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.dataset = json.loads(DATASET.read_text(encoding="utf-8"))

    def test_ground_truth_is_real_verified_crop_inventory(self):
        self.assertTrue(self.dataset["verification"]["independent"])
        self.assertEqual(len(self.dataset["cases"]), 9)
        for case in self.dataset["cases"]:
            with self.subTest(case=case["case_id"]):
                self.assertTrue((ROOT / case["image_path"]).is_file())
                self.assertEqual(case["provenance"]["verification_basis"],
                                 ["pdf_visual", "mineru_structured_latex"])
                self.assertRegex(case["exact_latex"], r"\\(?:Sigma|approx|frac|sqrt)|[=]")
                self.assertEqual(set(case["structure"]),
                                 {"fraction", "subscript", "superscript", "matrix", "root"})

    def test_structure_labels_capture_requested_forms(self):
        self.assertEqual(structure_fields(r"\\frac{x_1^2}{\\sqrt{y}}"), {
            "fraction": True, "subscript": True, "superscript": True,
            "matrix": False, "root": True,
        })
        self.assertFalse(structure_fields(r"x = 1")["matrix"])

    def test_score_distinguishes_literal_exact_from_structure(self):
        case = next(c for c in self.dataset["cases"] if c["case_id"] == "page_29_equation_13")
        exact = score_prediction(case, case["exact_latex"])
        alternate = score_prediction(case, case["exact_latex"].replace(r"\Sigma", r"\sum"))
        self.assertTrue(exact["exact"])
        self.assertTrue(exact["structure_exact"])
        self.assertFalse(alternate["exact"])
        self.assertTrue(alternate["structure_exact"])
        self.assertLess(alternate["symbol_accuracy"], 1.0)

    def test_model_override_is_recorded_without_changing_default(self):
        self.assertEqual(MathOCR().model, MODEL)
        self.assertEqual(MathOCR(model="qwen3:8b").model, "qwen3:8b")
        with self.assertRaises(ValueError):
            MathOCR(model=" ")

    def test_model_override_is_sent_to_ollama(self):
        with patch("extraction.math_ocr.http.client.HTTPConnection") as connection:
            response = connection.return_value.getresponse.return_value
            response.status = 200
            response.read.return_value = json.dumps({
                "response": json.dumps({"latex": "x", "uncertainty": ""}),
                "done": True,
            }).encode()
            path = ROOT / self.dataset["cases"][-1]["image_path"]
            MathOCR(model="qwen3:8b").recognize(path)
            payload = json.loads(connection.return_value.request.call_args.args[2])
            self.assertEqual(payload["model"], "qwen3:8b")


if __name__ == "__main__":
    unittest.main()
