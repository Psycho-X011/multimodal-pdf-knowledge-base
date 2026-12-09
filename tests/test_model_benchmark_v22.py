import unittest
from unittest.mock import Mock

from llm.llm_factory import choose_installed_model, default_model_for_role
from llm.model_benchmark import discover_candidates, run_benchmark


class ModelBenchmarkV22Tests(unittest.TestCase):
    def test_inventory_keeps_qwen3_vl_to_installed_vision_tags(self):
        client = Mock()
        client.list.return_value = {"models": [{"name": "qwen3-vl:8b"}, {"name": "qwen3:8b"}]}
        client.show.side_effect = lambda name: {"capabilities": ["vision"]} if name == "qwen3-vl:8b" else {"capabilities": ["completion"]}
        inventory = discover_candidates(client)
        self.assertEqual(inventory["qwen3_vl_candidates"], ["qwen3-vl:8b"])
        self.assertEqual(inventory["analysis_candidates"], ["qwen3-vl:8b"])
        self.assertEqual(inventory["qa_candidates"], ["qwen3-vl:8b", "qwen3:8b"])

    def test_benchmark_separates_tracks_and_records_memory(self):
        client = Mock()
        client.list.return_value = {"models": [{"name": "local:1b"}]}
        client.show.return_value = {"capabilities": ["completion"]}
        client.chat.return_value = {"message": {"content": "r = \\frac{x}{y}"}}
        report = run_benchmark(["local:1b"], client=client, pdf_path="missing.pdf")
        self.assertEqual({row["track"] for row in report["results"]}, {"analysis"})
        self.assertIn("memory_delta_bytes", report["results"][0])
        self.assertIsNone(report["selection"]["analysis_default"])

    def test_factory_does_not_select_uninstalled_fallback(self):
        self.assertIsNone(default_model_for_role([], "analysis"))
        self.assertEqual(choose_installed_model([{"name": "text:1b"}]), "text:1b")
        self.assertIsNone(choose_installed_model([{"name": "text:1b", "vision": False}], requires_vision=True))


if __name__ == "__main__":
    unittest.main()
