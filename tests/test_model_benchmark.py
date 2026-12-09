import unittest
from unittest.mock import Mock, patch

from llm.model_benchmark import run_benchmark


class ModelBenchmarkTests(unittest.TestCase):
    @patch("llm.model_benchmark.ollama.Client")
    def test_benchmark_records_measured_case_result(self, client_factory):
        message = Mock()
        message.content = r"r = \frac{x}{y}"
        response = Mock()
        response.message = message
        client_factory.return_value.chat.return_value = response
        report = run_benchmark(["mock:model"])
        self.assertTrue(report["results"][0]["available"])
        self.assertTrue(report["results"][0]["contains_expected_marker"])


if __name__ == "__main__":
    unittest.main()
