import unittest

from intelligence.decision_engine import DecisionEngine


class DecisionEngineTests(unittest.TestCase):
    def test_formula_query_uses_formula_aware_retrieval(self):
        result = DecisionEngine().decide("What is the formula x = y?")
        self.assertEqual(result["retrieval"], "hybrid_formula_aware")

    def test_manual_override_is_explicit(self):
        result = DecisionEngine().decide("summary", manual_overrides={"extractor": "docling"})
        self.assertEqual(result["extractor"], "docling")


if __name__ == "__main__":
    unittest.main()
