import json
import os
import unittest
from types import SimpleNamespace
from unittest.mock import patch

from llm.answer_validator import AnswerValidator
from llm.context_builder import ContextBuilder


class ClaimValidationV22Tests(unittest.TestCase):
    def setUp(self):
        self.chunk = {
            "content": "The speed is 3 m/s. Assume constant speed. Formula (LaTeX):\nv = d/t",
            "content_type": "formula",
            "metadata": {"document": "paper.pdf", "page_start": 4},
        }
        self.evidence_id = ContextBuilder.evidence_id(self.chunk)

    def test_structured_claims_validate_formula_numbers_units_and_assumption(self):
        answer = (
            f"[{self.evidence_id}] The speed is 3 m/s under the assumption of constant speed.\n"
            f"v = d/t [{self.evidence_id}]"
        )
        report = AnswerValidator().validate(
            answer, [self.chunk], require_formulas=True, require_assumptions=True
        )
        self.assertTrue(report["valid"], report)
        self.assertEqual(report["claims"][0]["numeric_values"], ["3"])
        self.assertIn("m/s", report["claims"][0]["units"])

    def test_numeric_claim_not_in_cited_evidence_is_rejected(self):
        answer = f"The speed is 4 m/s [{self.evidence_id}]"
        report = AnswerValidator().validate(answer, [self.chunk])
        self.assertIn("numeric_value_not_supported", report["errors"])

    def test_semantics_never_come_from_keyword_overlap(self):
        answer = f"The speed is 3 m/s [{self.evidence_id}]"
        report = AnswerValidator().validate(answer, [self.chunk], semantic=True)
        self.assertIn("semantic_unverified", report["errors"])
        self.assertFalse(report["semantic_verified"])

    def test_bounded_local_ollama_mock_can_verify_claims(self):
        class FakeClient:
            def __init__(self):
                self.kwargs = None

            def chat(self, **kwargs):
                self.kwargs = kwargs
                return SimpleNamespace(message=SimpleNamespace(content=json.dumps({"entailed": [True]})))

        client = FakeClient()
        report = AnswerValidator().validate(
            f"The speed is 3 m/s [{self.evidence_id}]",
            [self.chunk], semantic=True, semantic_client=client,
        )
        self.assertTrue(report["semantic_verified"])
        self.assertNotIn("semantic_unverified", report["errors"])
        self.assertLessEqual(len(client.kwargs["messages"][0]["content"]), 12000)

    def test_non_local_configuration_is_not_used(self):
        answer = f"The speed is 3 m/s [{self.evidence_id}]"
        with patch.dict(os.environ, {
            "ANSWER_VALIDATOR_OLLAMA_HOST": "https://example.invalid",
            "ANSWER_VALIDATOR_OLLAMA_MODEL": "test-model",
        }):
            report = AnswerValidator().validate(answer, [self.chunk], semantic=True)
        self.assertEqual(report["semantic_report"]["status"], "not_configured")


if __name__ == "__main__":
    unittest.main()
