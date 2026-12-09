import tempfile
import unittest
from pathlib import Path

from monitoring.metrics import collect_document_metrics


class MonitoringTests(unittest.TestCase):
    def test_document_metrics_are_counted_from_artifacts(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            path = Path(temp_dir) / "doc"
            path.mkdir()
            (path / "chunks.json").write_text(
                '{"chunks":[{"content_type":"formula"},{"content_type":"text"}]}',
                encoding="utf-8",
            )
            report = collect_document_metrics(temp_dir)
            self.assertEqual(report["documents"], 1)
            self.assertEqual(report["chunks_formula"], 1)


if __name__ == "__main__":
    unittest.main()
