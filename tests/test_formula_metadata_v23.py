import unittest

from intelligence.retriever import Retriever
from processing.formula_metadata import build_formula_metadata, normalize_formula_for_search


class FormulaMetadataV23Tests(unittest.TestCase):
    def test_exact_formula_is_preserved_and_generated_fields_are_marked(self):
        formula = r"r = \frac {x}{y}"
        metadata = build_formula_metadata(formula, context_before="Price and units are measured.",
                                           section_path=["Correlation"])
        self.assertEqual(metadata["formula_exact"], formula)
        self.assertTrue(metadata["generated"])
        self.assertEqual(metadata["generator"], "deterministic_formula_metadata_v23")
        self.assertEqual(metadata["generated_aliases"], metadata["aliases"])
        self.assertEqual(metadata["generated_description"], metadata["description"])
        self.assertIn("Correlation", metadata["section_terms"])

    def test_normalization_does_not_claim_distinct_expressions_equivalent(self):
        left = r"r = \frac{x}{y}"
        right = r"r = \frac{y}{x}"
        self.assertNotEqual(normalize_formula_for_search(left), normalize_formula_for_search(right))
        self.assertNotEqual(build_formula_metadata(left)["formula_fingerprint"],
                            build_formula_metadata(right)["formula_fingerprint"])

    def test_persian_query_maps_to_english_metadata(self):
        item = {"content_type": "formula", "metadata": {
            "formula": r"r = \frac{x}{y}", "context_before": "Correlation of measured variables",
            "section_path": ["Correlation"],
        }}
        self.assertGreater(Retriever._metadata_score("رابطه بین دو متغیر", item), 0)
        self.assertIn("variables", Retriever._formula_metadata(item)["aliases"])

    def test_generated_metadata_is_fallback_for_old_payloads(self):
        item = {"content_type": "formula", "metadata": {"formula": "x = y", "context_after": "Assume equal units"}}
        derived = Retriever._formula_metadata(item)
        self.assertTrue(derived["generated"])
        self.assertIn("units", derived)


if __name__ == "__main__":
    unittest.main()
