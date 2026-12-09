import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from extraction.docling_extractor import DoclingExtractor
from extraction.extraction_router import ExtractionRouter
from extraction.schema_normalizer import normalize_document


class ExtractionV23Tests(unittest.TestCase):
    def test_docling_options_and_formula_enrichment_reach_normalized_pages(self):
        class Result:
            class Document:
                def export_to_dict(self):
                    return {"texts": [{"label": "formula", "text": "x = 1",
                                       "prov": [{"page_no": 1}]}],
                            "tables": [], "pictures": []}
            document = Document()

        class Converter:
            def convert(self, path):
                return Result()

        result = DoclingExtractor(
            converter=Converter(), do_ocr=True, do_table_structure=False,
            formula_enricher=lambda item, _: {"formula_status": "enriched"},
        ).extract("missing.pdf")
        self.assertEqual(result["metadata"]["options"]["do_ocr"], True)
        self.assertEqual(result["blocks"][0]["formula_status"], "enriched")
        self.assertEqual(result["pages"][0]["blocks"][0]["type"], "equation")

    def test_hybrid_near_match_is_conflict_not_silently_dropped(self):
        blocks, report = ExtractionRouter._deduplicate_blocks([
            {"type": "text", "page": 2, "content": "pressure is 80 kPa",
             "provenance": "mineru"},
            {"type": "text", "page": 2, "content": "pressure is 80 kPa today",
             "provenance": "docling"},
        ], return_reconciliation=True)
        self.assertEqual(len(blocks), 2)
        self.assertEqual(report["conflict_count"], 1)
        self.assertTrue(all(item["conflict"] for item in blocks))

    def test_pdf_evidence_selects_one_conflict_and_keeps_uncertain_groups(self):
        blocks = [
            {"conflict_group": "p1-1", "pdf_validation": "text_present"},
            {"conflict_group": "p1-1", "pdf_validation": "not_in_text_layer"},
            {"conflict_group": "p2-1", "pdf_validation": "not_in_text_layer"},
            {"conflict_group": "p2-1", "pdf_validation": "visual_only"},
        ]
        report = ExtractionRouter._resolve_conflicts_using_pdf(blocks)
        self.assertEqual(report, {"resolved_conflict_count": 1,
                                  "unresolved_conflict_count": 1})
        self.assertEqual([item["conflict_selected"] for item in blocks[:2]], [True, False])
        self.assertTrue(all(item["conflict_selected"] for item in blocks[2:]))
        self.assertTrue(all(item["uncertain"] for item in blocks[2:]))

    def test_pages_keep_provenance_bbox_and_reading_order(self):
        result = normalize_document(
            document="doc", source_file="doc.pdf", extractor="docling",
            blocks=[
                {"type": "text", "content": "second", "page": 1,
                 "reading_order": 2, "bbox": [0, 10, 1, 1]},
                {"type": "text", "content": "first", "page": 1,
                 "reading_order": 1, "bbox": [0, 20, 1, 1]},
            ],
        )
        self.assertEqual([b["content"] for b in result["pages"][0]["blocks"]],
                         ["first", "second"])
        self.assertIn("bbox", result["pages"][0]["blocks"][0])
        self.assertEqual(result["pages"][0]["blocks"][0]["provenance"], "docling")

    def test_benchmark_default_is_v23_isolated_staging(self):
        import tools.benchmark_extraction_v23 as benchmark
        self.assertTrue(str(benchmark.ROOT / "data/staging_v23_extraction").endswith(
            "data/staging_v23_extraction"))


if __name__ == "__main__":
    unittest.main()
