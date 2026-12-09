import json
import tempfile
import unittest
from pathlib import Path

from processing.chunker import ContentChunker
from vector_store.index_integrity import (
    build_pipeline_config,
    build_pipeline_manifest,
    validate_artifacts,
)
from vector_store.qdrant_manager import QdrantManager


class IndexIntegrityTests(unittest.TestCase):

    def test_stable_chunk_ids_survive_reprocessing(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            structured = root / "doc" / "structured_content.json"
            structured.parent.mkdir()
            payload = {
                "pages": [{
                    "page_idx": 0,
                    "blocks": [
                        {"type": "text", "content": "Definition of x."},
                        {"type": "equation", "content": r"x = 1", "image_source": "x.jpg"},
                    ],
                }]
            }
            structured.write_text(json.dumps(payload), encoding="utf-8")

            first = ContentChunker().process(structured)
            second = ContentChunker().process(structured)

            self.assertEqual(
                [item["chunk_id"] for item in first["chunks"]],
                [item["chunk_id"] for item in second["chunks"]],
            )

    def test_artifact_validation_and_manifest_formula_metadata(self):
        chunks = [{
            "chunk_id": "formula-1",
            "content_type": "formula",
            "content": r"Formula (LaTeX): x = 1",
        }]
        embedded = [dict(chunks[0], embedding=[0.1, 0.2])]
        result = validate_artifacts(chunks, embedded, expected_dimension=2)
        self.assertEqual(result["formula_count"], 1)

        config = build_pipeline_config(
            chunker_version="test",
            chunk_size=500,
            chunk_overlap=0,
            embedding_model="test-model",
            embedding_dimension=2,
        )
        manifest = build_pipeline_manifest(
            document="doc",
            source_file="doc.pdf",
            source_sha256="source",
            config=config,
            embedded_chunks=embedded,
            indexed=True,
            indexed_at="now",
        )
        self.assertEqual(manifest["formula_chunk_ids"], ["formula-1"])
        self.assertEqual(manifest["content_type_counts"], {"formula": 1})

    def test_extraction_mode_and_policy_are_cache_identity(self):
        common = dict(chunker_version="test", chunk_size=500, chunk_overlap=0,
                      embedding_model="test-model", embedding_dimension=2)
        mineru = build_pipeline_config(**common, extraction_mode="mineru")
        hybrid = build_pipeline_config(**common, extraction_mode="hybrid")
        self.assertNotEqual(mineru, hybrid)

    def test_staging_qdrant_upsert_is_idempotent_and_detects_stale(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            manager = QdrantManager(
                storage_path=temp_dir,
                collection_name="staging",
                vector_size=2,
            )
            chunks = [
                {
                    "chunk_id": "doc-1",
                    "content": "one",
                    "content_type": "text",
                    "metadata": {"document": "doc"},
                },
                {
                    "chunk_id": "doc-2",
                    "content": "two",
                    "content_type": "formula",
                    "metadata": {"document": "doc"},
                },
            ]
            vectors = [[1.0, 0.0], [0.0, 1.0]]
            manager.upsert_chunks(chunks, vectors)
            manager.upsert_chunks(chunks, vectors)
            self.assertEqual(manager.count_document("doc"), 2)
            report = manager.verify_document_index("doc", ["doc-1"])
            self.assertEqual(report["stale_chunk_ids"], ["doc-2"])
            self.assertFalse(report["consistent"])
            manager.close()


if __name__ == "__main__":
    unittest.main()
