import unittest

from extraction.extraction_validator import (
    compare_extractions,
    preserve_image_only_formula,
    validate_formula,
)


class ExtractionValidatorTests(unittest.TestCase):
    def test_formula_validation_never_fabricates_image_only_latex(self):
        result = validate_formula({"type": "formula", "image_source": "eq.jpg"})
        self.assertFalse(result["valid"])
        self.assertIsNone(result["latex"])
        self.assertEqual(result["original_image"], "eq.jpg")

    def test_image_only_candidate_is_explicitly_unverified(self):
        result = preserve_image_only_formula({
            "type": "formula",
            "image_source": "eq.jpg",
            "provenance": "mineru",
        })
        self.assertTrue(result["requires_math_ocr"])
        self.assertIsNone(result["latex"])

    def test_comparison_reports_missing_and_duplicate_content(self):
        first = {
            "extractor": "mineru",
            "blocks": [
                {"type": "text", "page": 1, "content": "A"},
                {"type": "formula", "page": 2, "content": r"x = 1"},
            ],
        }
        second = {
            "extractor": "docling",
            "blocks": [{"type": "text", "page": 1, "content": "A"}],
        }
        result = compare_extractions(first, second)
        self.assertTrue(result["has_conflict"])
        self.assertTrue(result["missing_in_second"])

    def test_comparison_reports_page_and_special_block_coverage(self):
        result = compare_extractions(
            {"extractor": "mineru", "blocks": [
                {"type": "text", "page": 2, "content": "A"},
                {"type": "image", "page": 3, "content": "", "visual_kind": "diagram"},
            ]},
            {"extractor": "docling", "blocks": [
                {"type": "text", "page": 2, "content": "A"},
                {"type": "formula", "page": 4, "content": "x = 1"},
            ]},
        )
        self.assertEqual(result["first_coverage"]["pages"], [2, 3])
        self.assertEqual(result["first_coverage"]["diagram_blocks"], 1)
        self.assertEqual(result["second_coverage"]["formula_blocks"], 1)
        self.assertEqual(result["pages_only_in_second"], [4])


if __name__ == "__main__":
    unittest.main()
