import tempfile
import unittest
from unittest.mock import Mock

from intelligence.retriever import Retriever
from vector_store.qdrant_manager import QdrantManager


def chunk(identifier, content, document="book", page=1, kind="text", index=0):
    return dict(chunk_id=identifier, content=content, content_type=kind,
                metadata=dict(document=document, page_start=page, page_end=page,
                              chunk_index=index))


def store(payloads, hits=()):
    manager = Mock()
    manager.count.return_value = len(payloads)
    manager.iter_payloads.return_value = payloads
    manager.search.return_value = list(hits)
    return manager


class HybridRetrievalTests(unittest.TestCase):
    def test_full_corpus_not_candidate_pool_prefix(self):
        payloads = [chunk(str(i), "unrelated") for i in range(150)]
        payloads.append(chunk("target", "needle"))
        manager = store(payloads)
        result = Retriever(manager).retrieve_hybrid("needle", [1.0], candidate_pool=1)
        manager.iter_payloads.assert_called_once_with(limit=151)
        self.assertEqual(result[0]["chunk_id"], "target")
        self.assertEqual(result[0]["score"], 0)
        self.assertNotIn("dense_rank", result[0])
        self.assertAlmostEqual(result[0]["fusion_score"], 1 / 61)

    def test_true_bm25_term_frequency_and_length(self):
        scores = Retriever._bm25("rare", [chunk("a", "rare rare"),
                                          chunk("b", "rare filler"), chunk("c", "filler")])
        self.assertGreater(scores[0], scores[1])
        self.assertEqual(scores[2], 0)

    def test_rrf_formula_and_semantic_channels(self):
        text = chunk("text", "formula definition")
        formula = chunk("formula", r"formula x = \frac{x}{y}", kind="formula")
        manager = store([text, formula], [{"payload": text, "score": 0.8},
                                          {"payload": formula, "score": -0.2}])
        result = Retriever(manager).retrieve_hybrid(r"formula x = \frac{x}{y}", [1.0])
        self.assertEqual(result[0]["chunk_id"], "formula")
        self.assertEqual(result[0]["score"], -0.2)
        self.assertEqual(result[0]["semantic_score"], -0.2)
        self.assertAlmostEqual(result[0]["fusion_score"], 1 / 62 + 2 / 61)

    def test_normalization(self):
        self.assertEqual(Retriever.tokenize("كِتاب يک ١۲ می\u200cرود"),
                         Retriever.tokenize("کتاب یک 12 می رود"))
        self.assertIn(r"\frac", Retriever.tokenize(r"فرمول \frac{x}{y}"))

    def test_filters_apply_to_dense_lexical_and_neighbors(self):
        payloads = [chunk("wrong_doc", "needle", document="other"),
                    chunk("wrong_page", "needle", page=5),
                    chunk("wrong_type", "needle", kind="formula"),
                    chunk("right", "needle", page=2)]
        manager = store(payloads, [{"payload": p, "score": 0.8} for p in payloads])
        retriever = Retriever(manager).configure(document="book", page_start=2,
                                                page_end=3, content_type="text", neighbor_window=1)
        self.assertEqual([p["chunk_id"] for p in retriever.retrieve_hybrid("needle", [1], limit=1)], ["right"])
        self.assertEqual(manager.search.call_args.kwargs["limit"], 30)
        self.assertEqual([p["chunk_id"] for p in retriever.retrieve([1], limit=1)], ["right"])
        self.assertEqual(manager.search.call_args.kwargs["limit"], 4)

    def test_neighbors_bounded_same_document_no_inherited_scores(self):
        payloads = [chunk("seed", "needle", index=2), chunk("before", "context", index=1),
                    chunk("after", "context", index=3), chunk("far", "context", index=8),
                    chunk("other", "context", document="other", index=2)]
        result = Retriever(store(payloads)).configure(neighbor_window=1, max_neighbors=1).retrieve_hybrid(
            "needle", [1], limit=4)
        self.assertEqual(len(result), 2)
        self.assertEqual(result[1]["neighbor_of"], "seed")
        self.assertEqual(result[1]["score"], 0)
        self.assertEqual(result[1]["fusion_score"], 0)

    def test_temporary_qdrant_full_corpus_and_filter(self):
        with tempfile.TemporaryDirectory() as directory:
            manager = QdrantManager(storage_path=directory, vector_size=2)
            try:
                payloads = [chunk(str(i), "filler", document="other") for i in range(130)]
                payloads.append(chunk("target", "needle", page=3))
                manager.upsert_chunks(payloads, [[1.0, 0.0]] * len(payloads))
                retriever = Retriever(manager).configure(document="book", page_start=3, page_end=3)
                result = retriever.retrieve_hybrid("needle", [1.0, 0.0], limit=1, candidate_pool=1)
                self.assertEqual(result[0]["chunk_id"], "target")
                self.assertEqual(result[0]["bm25_rank"], 1)
            finally:
                manager.close()

    def test_invalid_limits(self):
        retriever = Retriever(store([]))
        with self.assertRaises(ValueError):
            retriever.retrieve_hybrid("x", [1], limit=0)
        with self.assertRaises(ValueError):
            retriever.retrieve([], limit=1)

    def test_query_decomposition_keeps_original_and_separates_facets(self):
        query = "Find the source equation, near the correlation section; give the page."
        plan = Retriever.decompose_query(query)
        self.assertEqual(plan["original"], query)
        self.assertTrue(plan["multi_clause"])
        self.assertIn("equation", plan["formula_terms"])
        self.assertIn("section", plan["context_terms"])
        self.assertIn("find", plan["task_terms"])

    def test_context_representation_preserves_formula_and_uses_section_neighbors(self):
        formula = chunk("formula", r"r = \\frac{x}{y}", kind="formula", index=2)
        formula["metadata"].update(section_path=["Correlation", "Worked example"],
                                    context_before="Price and units are compared.")
        neighbor = chunk("parent", "Correlation section discusses price and units.", index=1)
        neighbor["metadata"]["section_path"] = ["Correlation"]
        retriever = Retriever(store([neighbor, formula]))
        plan = retriever.decompose_query("Which source equation is in the correlation section? Give the page.")
        representation = retriever._representation(formula, [neighbor, formula])
        self.assertEqual(representation["formula_exact"], r"r = \\frac{x}{y}")
        self.assertGreater(retriever._context_score(plan, formula, [neighbor, formula]), 0)

    def test_context_channel_preserves_evidence_fields(self):
        target = chunk("target", r"r = \\frac{x}{y}", kind="formula", index=2)
        target["metadata"].update(section_path=["Correlation"], context_before="Correlation uses price and units.")
        distractor = chunk("distractor", "A nearby worked calculation.", index=1)
        distractor["metadata"]["section_path"] = ["Other"]
        manager = store([distractor, target], [{"payload": distractor, "score": 0.9},
                                                {"payload": target, "score": 0.1}])
        result = Retriever(manager).retrieve_hybrid(
            "Which source equation is in the correlation section? Give the page.", [1], limit=2)
        target_result = next(item for item in result if item["chunk_id"] == "target")
        self.assertEqual(target_result["content"], target["content"])
        self.assertEqual(target_result["content"], target["content"])
        self.assertIn("context_score", target_result)


if __name__ == "__main__":
    unittest.main()
