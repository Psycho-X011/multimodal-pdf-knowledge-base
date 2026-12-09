import unittest

from llm.evidence_gate import EvidenceGate


class EvidenceGateTests(unittest.TestCase):
    def test_formula_requires_formula_and_real_citation(self):
        gate = EvidenceGate()
        result = gate.assess("What is the formula x = y?", [{
            "content": "x = y",
            "content_type": "formula",
            "metadata": {"document": "doc", "page_start": 2},
        }])
        self.assertEqual(result["status"], "sufficient")

    def test_uncited_content_is_not_sufficient(self):
        result = EvidenceGate().assess("Define x", [{"content": "x is a value"}])
        self.assertEqual(result["status"], "insufficient")


if __name__ == "__main__":
    unittest.main()
