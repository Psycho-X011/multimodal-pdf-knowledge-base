import unittest
import json
import tempfile
from pathlib import Path
from unittest.mock import Mock

from intelligence.retriever import Retriever
from llm.evidence_gate import EvidenceGate
from processing.formula_metadata import bilingual_terms
from tools.evaluate_v24_priorities_07_09 import run


class V24Priority079RegressionTests(unittest.TestCase):
    def test_persian_pearson_terms_are_available_to_formula_search(self):
        terms = set(bilingual_terms("فرمول ضریب همبستگی پیرسون"))
        self.assertIn("formula", terms)
        self.assertIn("correlation", terms)
        self.assertIn("pearson", terms)

    def test_identifier_question_does_not_accept_unrelated_citation(self):
        result = EvidenceGate().assess(
            "What is the ISBN of this book?",
            [{
                "content": "The book describes business analytics tools.",
                "metadata": {"document": "book", "page_start": 1},
                "score": 0.9,
            }],
        )
        self.assertEqual(result["status"], "insufficient")

    def test_hybrid_retrieval_can_be_document_scoped(self):
        payload = {
            "chunk_id": "formula",
            "content": r"Pearson correlation formula r = \frac{x}{y}",
            "content_type": "formula",
            "metadata": {"document": "book", "page_start": 30, "page_end": 30,
                         "section_path": ["Pearson correlation"]},
        }
        manager = Mock()
        manager.count.return_value = 1
        manager.iter_payloads.return_value = [payload]
        manager.search.return_value = [{"payload": payload, "score": 0.8}]
        retriever = Retriever(manager).configure(document="book")
        result = retriever.retrieve_hybrid(
            "فرمول ضریب همبستگی پیرسون", [1.0], limit=1, candidate_pool=1
        )
        self.assertEqual(result[0]["metadata"]["document"], "book")
        self.assertGreater(result[0]["formula_score"], 0)

    def test_calculation_query_uses_formula_channel(self):
        self.assertTrue(Retriever.is_formula_query("What is the sum x*y?"))

    def test_visual_question_abstains_without_visual_evidence(self):
        result = EvidenceGate().assess(
            "What does the manometer image show?",
            [{
                "content": "The lecture discusses energy engineering.",
                "content_type": "text",
                "metadata": {"document": "thermodynamics", "page_start": 1},
                "score": 0.9,
            }],
        )
        self.assertEqual(result["status"], "insufficient")

    def test_priority_audit_does_not_turn_missing_multimodal_labels_into_accuracy(self):
        with tempfile.TemporaryDirectory() as directory:
            staging = Path(directory) / "staging"
            processed = staging / "processed" / "doc"
            processed.mkdir(parents=True)
            (processed / "chunks.json").write_text(
                json.dumps({"chunks": [{"content_type": "table"},
                                         {"content_type": "chart"},
                                         {"content_type": "image"}]}),
                encoding="utf-8")
            report = run(staging, Path(directory) / "report")
            self.assertEqual(report["answer_accuracy"]["table_chart_image"]["status"],
                             "unavailable")
            self.assertEqual(report["feedback_ml"]["ml_accuracy"]["status"],
                             "unavailable")
            self.assertFalse(report["production_writes"])

    def test_priority_audit_exposes_the_four_mcp_tools_and_guard(self):
        with tempfile.TemporaryDirectory() as directory:
            staging = Path(directory) / "staging"
            (staging / "processed").mkdir(parents=True)
            report = run(staging, Path(directory) / "report")
            self.assertEqual(report["integrations"]["mcp_four_tools"]["status"], "pass")
            self.assertEqual(report["integrations"]["production_write_guard"]["status"], "pass")


if __name__ == "__main__":
    unittest.main()
