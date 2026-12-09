import unittest

from machine_learning.evaluator import evaluate_predictions
from machine_learning.evidence_evaluator import EvidenceEvaluator
from machine_learning.query_classifier import QueryClassifier


class MachineLearningTests(unittest.TestCase):
    def test_query_classifier_trains_on_explicit_labels(self):
        classifier = QueryClassifier().fit(
            ["What is the formula?", "Summarize the document", "فرمول چیست؟", "مقاله را خلاصه کن"],
            ["formula", "summary", "formula", "summary"],
        )
        result = classifier.predict(["فرمول x = y چیست؟"])
        self.assertEqual(len(result), 1)

    def test_evidence_evaluator_requires_training(self):
        evaluator = EvidenceEvaluator()
        with self.assertRaises(RuntimeError):
            evaluator.predict(["question"])

    def test_metrics_are_computed_from_supplied_labels(self):
        result = evaluate_predictions(["a", "b"], ["a", "a"])
        self.assertEqual(result["sample_count"], 2)
        self.assertGreaterEqual(result["accuracy"], 0)


if __name__ == "__main__":
    unittest.main()
