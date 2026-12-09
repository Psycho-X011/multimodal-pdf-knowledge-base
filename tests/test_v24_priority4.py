import unittest

from intelligence.retriever import Retriever
from tools.acceptance_v24_priority4 import generate_priority4_cases
from tools.acceptance_v24 import validate_independence, load_json


class V24Priority4Tests(unittest.TestCase):
    def test_priority4_acceptance_set_is_new_and_formula_free(self):
        benchmark = load_json("data/benchmarks/formula_benchmark_v22.json")
        source = load_json(benchmark["source"])
        cases = generate_priority4_cases(benchmark)
        self.assertEqual(len(cases), 36)
        result = validate_independence(cases, benchmark, source)
        self.assertTrue(result["independent"])
        self.assertTrue(all(row["split"] == "independent_acceptance_v24_priority4" for row in cases))

    def test_decomposition_exposes_clause_facets_without_rewriting_query(self):
        query = "Locate the source equation near the correlation section; report the printed page."
        plan = Retriever.decompose_query(query)
        self.assertEqual(plan["original"], query)
        self.assertEqual(len(plan["clause_facets"]), 2)
        self.assertTrue(any(facet["formula"] for facet in plan["clause_facets"]))
        self.assertTrue(any(facet["context"] for facet in plan["clause_facets"]))

    def test_expanded_parent_neighbor_view_does_not_mutate_source_fields(self):
        target = {"chunk_id": "target", "content_type": "formula",
                  "content": "r = x / y", "metadata": {
                      "document": "book", "chunk_index": 2,
                      "section_path": ["Correlation", "Worked example"],
                      "formula": "r = x / y"}}
        parent = {"chunk_id": "parent", "content_type": "text",
                  "content": "Correlation of measured variables", "metadata": {
                      "document": "book", "chunk_index": 1,
                      "section_path": ["Correlation"]}}
        original = dict(target["metadata"])
        text = Retriever._search_text(target, [parent, target])
        self.assertIn("Correlation of measured variables", text)
        self.assertEqual(target["metadata"], original)
        self.assertEqual(Retriever._representation(target, [parent, target])["formula_exact"], "r = x / y")


if __name__ == "__main__":
    unittest.main()
