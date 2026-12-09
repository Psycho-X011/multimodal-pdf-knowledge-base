import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from extraction.docling_extractor import DoclingExtractor
from extraction.extraction_router import ExtractionRouter
from extraction.schema_normalizer import normalize_document
from extraction.mineru_extractor import MinerUExtractor


class ExtractorArchitectureTests(unittest.TestCase):
    def test_normalized_schema_preserves_provenance_and_pages(self):
        result = normalize_document(
            document="doc",
            source_file="doc.pdf",
            extractor="test",
            blocks=[{"type": "formula", "content": r"x = 1", "page": 3}],
        )
        self.assertEqual(result["schema_version"], "1")
        self.assertEqual(result["blocks"][0]["provenance"], "test")
        self.assertEqual(result["blocks"][0]["page"], 3)

    def test_docling_export_mapping_preserves_formula_and_table(self):
        blocks = DoclingExtractor._blocks_from_export({
            "texts": [{
                "label": "formula",
                "text": r"x = y + 1",
                "prov": [{"page_no": 2, "bbox": {"l": 1}}],
            }],
            "tables": [{
                "label": "table",
                "prov": [{"page_no": 4}],
                "data": {"table_cells": [{"text": "A"}, {"text": "B"}]},
            }],
        })
        self.assertEqual([item["type"] for item in blocks], ["formula", "table"])
        self.assertEqual(blocks[0]["content"], r"x = y + 1")
        self.assertEqual(blocks[1]["page"], 4)

    def test_router_rejects_unknown_mode(self):
        with self.assertRaises(ValueError):
            ExtractionRouter().extract("doc.pdf", mode="unknown")

    def test_router_deduplicates_hybrid_blocks_and_keeps_sources(self):
        blocks = ExtractionRouter._deduplicate_blocks([
            {"type": "text", "page": 2, "content": "A", "provenance": "mineru"},
            {"type": "text", "page": 2, "content": " A ", "provenance": "docling"},
        ])
        self.assertEqual(len(blocks), 1)
        self.assertEqual(blocks[0]["provenance_sources"], ["mineru", "docling"])
        self.assertEqual(blocks[0]["duplicate_count"], 2)

    def test_selected_mineru_pages_restore_source_page_numbers(self):
        with TemporaryDirectory() as temp_dir:
            structured = Path(temp_dir) / "structured_content.json"
            structured.write_text(
                '{"pages":[{"page_idx":0,"blocks":[{"type":"text","content":"x"}]}]}',
                encoding="utf-8",
            )
            result = MinerUExtractor.from_structured(
                structured,
                Path("thermo.pdf"),
                source_pages=[2],
            )
        self.assertEqual(result["blocks"][0]["page"], 2)

    def test_docling_page_range_is_forwarded(self):
        class FakeResult:
            class Document:
                def export_to_dict(self):
                    return {"texts": [], "tables": [], "pictures": []}
            document = Document()

        class FakeConverter:
            def __init__(self):
                self.args = None

            def convert(self, path, *, page_range):
                self.args = (path, page_range)
                return FakeResult()

        converter = FakeConverter()
        result = DoclingExtractor(page_range=(2, 7), converter=converter).extract("thermo.pdf")
        self.assertEqual(converter.args[1], (2, 7))
        self.assertEqual(result["metadata"]["page_range"], [2, 7])

    def test_mineru_default_adapter_runner_uses_temporary_output(self):
        calls = []

        def runner(pdf_path, output_dir):
            calls.append(Path(output_dir))
            Path(output_dir, "structured_content.json").write_text(
                '{"pages": [{"page_idx": 0, "blocks": []}]}', encoding="utf-8"
            )

        result = MinerUExtractor(runner=runner).extract("thermo.pdf")
        self.assertEqual(result["blocks"], [])
        self.assertTrue(calls[0].name.startswith("mineru_adapter_result_"))
        self.assertNotEqual(calls[0], Path("data/processed/pdf/thermo"))


if __name__ == "__main__":
    unittest.main()
