import tempfile
import unittest
from pathlib import Path

from feedback.feedback_store import FeedbackStore


class FeedbackStoreTests(unittest.TestCase):
    def test_feedback_is_stored_and_exported(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            store = FeedbackStore(Path(temp_dir) / "feedback.sqlite3")
            store.add("q", ["chunk-1"], "missing_formula")
            rows = store.export_relevance_rows()
            self.assertEqual(len(rows), 1)
            self.assertEqual(rows[0][2], "missing_formula")

    def test_unknown_category_is_rejected(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            store = FeedbackStore(Path(temp_dir) / "feedback.sqlite3")
            with self.assertRaises(ValueError):
                store.add("q", [], "unknown")


if __name__ == "__main__":
    unittest.main()
