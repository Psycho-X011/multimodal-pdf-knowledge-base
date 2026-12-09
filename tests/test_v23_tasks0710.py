import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

from llm.model_benchmark import run_benchmark
from llm.ollama_provider import OllamaProvider
from ui.backend import StagingPipeline
from ui.backend import streaming_capability
from ui.store import ChatStore


class _Stream:
    def __init__(self):
        self.closed = False

    def __iter__(self):
        return iter([
            {"message": {"content": "one"}},
            {"message": {"content": " two"}},
        ])

    def close(self):
        self.closed = True


class V23Tasks0710Tests(unittest.TestCase):
    def test_ollama_provider_streams_and_closes_sdk_iterator(self):
        stream = _Stream()
        client = Mock()
        client.chat.return_value = stream
        provider = OllamaProvider(model="local:test")
        provider.client = client
        self.assertEqual(list(provider.stream_generate("hello")), ["one", " two"])
        client.chat.assert_called_once_with(
            model="local:test", messages=[{"role": "user", "content": "hello"}], stream=True)
        self.assertTrue(stream.closed)

    def test_streaming_capability_inspects_selected_provider(self):
        provider = Mock()
        provider.stream_generate = lambda prompt: iter(["ok"])
        provider.close = Mock()
        with patch("llm.llm_factory.create_llm_provider", return_value=provider) as factory:
            result = streaming_capability("ollama")
        factory.assert_called_once_with(provider_env="MCP_LLM_PROVIDER", provider_name="ollama")
        self.assertTrue(result["supported"])

    def test_benchmark_keeps_failure_labels_out_of_model_selection(self):
        client = Mock()
        client.list.return_value = {"models": [{"name": "local:1b"}]}
        client.show.return_value = {"capabilities": ["completion"]}
        client.chat.return_value = {"message": {"content": "wrong"}}
        report = run_benchmark(["local:1b"], client=client, pdf_path="missing.pdf")
        self.assertIsNone(report["selection"]["analysis_default"])
        self.assertEqual(report["selection"]["validation"].split(";")[0],
                         "all measured cases in a track must pass")
        self.assertTrue(all(row["failure_labels"] for row in report["results"]))
        self.assertIn("missing_expected_marker", report["results"][0]["failure_labels"])
        self.assertIn("not training", report["note"])

    def test_staging_error_is_recorded_and_qdrant_is_closed(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            pdf = root / "fresh.pdf"
            import fitz
            document = fitz.open()
            document.new_page().insert_text((72, 72), "A fresh staging fixture.")
            document.save(str(pdf))
            document.close()
            store = ChatStore(root / "ui.sqlite3")
            closed = []

            class BadQdrant:
                def upsert_chunks(self, chunks, embeddings):
                    raise RuntimeError("synthetic upsert failure")

                def close(self):
                    closed.append(True)

            pipeline = StagingPipeline(
                root / "staging", store,
                extractor_factory=lambda *_args, **_kwargs: Mock(extract=lambda _path: {
                    "document": "fresh", "source_file": "fresh.pdf",
                    "blocks": [{"type": "text", "content": "fact", "page": 1}]}),
                embedder_factory=lambda: Mock(embed_chunks=lambda chunks: [[1.0] for _ in chunks]),
                qdrant_factory=lambda _dimension: BadQdrant(),
            )
            with self.assertRaisesRegex(RuntimeError, "synthetic upsert failure"):
                pipeline.run(pdf)
            self.assertTrue(closed)
            self.assertEqual(store.jobs()[0]["status"], "error")


if __name__ == "__main__":
    unittest.main()
