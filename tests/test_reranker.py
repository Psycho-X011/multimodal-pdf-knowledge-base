import sys
import types
import unittest
from unittest.mock import Mock, patch

from intelligence.reranker import LocalReranker


class RerankerTests(unittest.TestCase):
    def setUp(self):
        self.candidates = [dict(content="first", score=0.8, semantic_score=0.8, fusion_score=0.02),
                           dict(content="second", score=0.2, semantic_score=0.2, fusion_score=0.01)]

    def test_default_is_honest_order_preserving_fallback(self):
        with patch.dict(sys.modules, {"sentence_transformers": None}):
            reranker = LocalReranker()
            result = reranker.rerank("second", self.candidates)
            self.assertEqual(result[0]["content"], "first")
            self.assertIsNone(result[0]["rerank_score"])
            self.assertEqual(result[0]["rerank_reason"], "disabled")
            self.assertIsNone(reranker.score("first", "first"))
        self.assertNotIn("rerank_score", self.candidates[0])

    def test_model_scores_batch_pool_and_scores_preserved(self):
        model = Mock()
        model.predict.return_value = [-2.0, 4.0]
        reranker = LocalReranker(model).configure(batch_size=2, candidate_pool=2)
        result = reranker.rerank("query", self.candidates + [dict(content="outside")], final_k=2)
        self.assertEqual(result[0]["content"], "second")
        self.assertEqual(result[0]["rerank_score"], 4.0)
        self.assertEqual(result[0]["score"], 0.2)
        self.assertEqual(result[0]["semantic_score"], 0.2)
        self.assertEqual(result[0]["fusion_score"], 0.01)
        self.assertEqual(model.predict.call_args.args[0], [("query", "first"), ("query", "second")])
        self.assertEqual(model.predict.call_args.kwargs["batch_size"], 2)
        self.assertEqual(result[0]["rerank_score_type"], "logit")

    def test_lazy_local_only_and_explicit_download_configuration(self):
        factory = Mock()
        factory.return_value.predict.return_value = [1.0, 2.0]
        module = types.SimpleNamespace(CrossEncoder=factory)
        with patch.dict(sys.modules, {"sentence_transformers": module}):
            reranker = LocalReranker().configure(enabled=True, device="mps")
            factory.assert_not_called()
            reranker.rerank("q", self.candidates)
            factory.assert_called_once_with("BAAI/bge-reranker-v2-m3", device="mps", local_files_only=True)
            reranker.rerank("q", self.candidates)
            self.assertEqual(factory.call_count, 1)
            reranker.configure(enabled=True, allow_download=True)
            reranker.rerank("q", self.candidates)
            self.assertFalse(factory.call_args.kwargs["local_files_only"])

    def test_load_failure_cached_and_inference_failure_honest(self):
        factory = Mock(side_effect=OSError("not cached"))
        with patch.dict(sys.modules, {"sentence_transformers": types.SimpleNamespace(CrossEncoder=factory)}):
            reranker = LocalReranker().configure(enabled=True)
            for _ in range(2):
                result = reranker.rerank("q", self.candidates)
                self.assertEqual(result[0]["rerank_reason"], "load_failed:OSError")
            self.assertEqual(factory.call_count, 1)
        for scores in ([float("nan"), 1.0], [1.0]):
            result = LocalReranker(Mock(predict=Mock(return_value=scores))).rerank("q", self.candidates)
            self.assertEqual(result[0]["content"], "first")
            self.assertEqual(result[0]["rerank_status"], "unavailable")
        self.assertIsNone(LocalReranker(Mock(predict=Mock(side_effect=RuntimeError))).score("q", "c"))

    def test_empty_and_zero_do_not_load(self):
        reranker = LocalReranker().configure(enabled=True)
        with patch.object(reranker, "_load") as load:
            self.assertEqual(reranker.rerank("q", []), [])
            self.assertEqual(reranker.rerank("q", self.candidates, final_k=0), [])
            load.assert_not_called()


if __name__ == "__main__":
    unittest.main()
