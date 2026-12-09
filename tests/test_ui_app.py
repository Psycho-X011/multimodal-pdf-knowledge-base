import unittest
from unittest.mock import patch

from ui.app import answer, create_app


class UIAppTests(unittest.TestCase):
    def test_empty_question_is_safe(self):
        self.assertIn("enter", answer("", [] ).lower())

    @patch("ui.app._run_async", return_value="PDF answer")
    def test_answer_delegates_to_mcp_agent(self, run):
        self.assertEqual(answer("What is in the PDF?", []), "PDF answer")
        run.assert_called_once()

    def test_app_can_be_constructed(self):
        self.assertIsNotNone(create_app())


if __name__ == "__main__":
    unittest.main()
