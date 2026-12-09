import json
import tempfile
import unittest
from pathlib import Path

from processing.chunker import ContentChunker


PROJECT_ROOT = Path(__file__).resolve().parents[1]
BUSINESS_STRUCTURED_CONTENT = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "pdf"
    / "Key_Business_Analytics_The_60+_Tools_Every_Manager_Needs_to_Turn"
    / "structured_content.json"
)


class FormulaChunkingTests(unittest.TestCase):

    def run_chunker(self, data):

        with tempfile.TemporaryDirectory() as temp_dir:
            temp_dir = Path(temp_dir)
            input_path = temp_dir / "structured_content.json"
            output_path = temp_dir / "chunks.json"

            input_path.write_text(
                json.dumps(data, ensure_ascii=False),
                encoding="utf-8"
            )

            result = ContentChunker().process(
                input_path=input_path,
                output_path=output_path
            )

            self.assertTrue(output_path.is_file())
            return result

    def test_equation_blocks_create_independent_formula_chunks(self):

        formula = r"r = \frac {x}{y}"
        data = {
            "pages": [{
                "page_idx": 0,
                "blocks": [
                    {
                        "type": "paragraph_title",
                        "content": "Correlation"
                    },
                    {
                        "type": "text",
                        "content": "The variables are defined before the equation."
                    },
                    {
                        "type": "equation",
                        "bbox": [0, 0, 10, 10],
                        "content": formula,
                        "image_source": "images/equation.jpg"
                    },
                    {
                        "type": "text",
                        "content": "The result is interpreted under the stated assumptions."
                    },
                    {
                        "type": "equation",
                        "bbox": [0, 20, 10, 30],
                        "content": formula,
                        "image_source": "images/equation-2.jpg"
                    }
                ]
            }]
        }

        result = self.run_chunker(data)
        formulas = [
            chunk for chunk in result["chunks"]
            if chunk["content_type"] == "formula"
        ]

        self.assertEqual(len(formulas), 2)
        self.assertIn(formula, formulas[0]["content"])
        self.assertEqual(
            [chunk["metadata"]["formula"] for chunk in formulas],
            [formula, formula]
        )
        self.assertTrue(formulas[0]["metadata"]["document"])
        self.assertEqual(formulas[0]["metadata"]["pages"], [1])
        self.assertEqual(
            formulas[0]["metadata"]["image_source"],
            "images/equation.jpg"
        )
        self.assertEqual(
            formulas[0]["metadata"]["block_metadata"]["bbox"],
            [0, 0, 10, 10]
        )
        self.assertIn(
            "The variables are defined before the equation.",
            formulas[0]["content"]
        )
        self.assertIn(
            "The result is interpreted under the stated assumptions.",
            formulas[0]["content"]
        )
        self.assertEqual(
            [chunk["metadata"]["formula_index"] for chunk in formulas],
            [0, 1]
        )
        self.assertEqual(
            len({chunk["chunk_id"] for chunk in formulas}),
            2
        )

    def test_existing_content_types_continue_to_create_chunks(self):

        data = {
            "pages": [{
                "page_idx": 1,
                "blocks": [
                    {"type": "text", "content": "Text content."},
                    {
                        "type": "table",
                        "content": "<table><tr><td>1</td></tr></table>",
                        "image_source": "images/table.jpg"
                    },
                    {
                        "type": "chart",
                        "content": "A chart description.",
                        "image_source": "images/chart.jpg"
                    },
                    {
                        "type": "image",
                        "content": "An image caption.",
                        "image_source": "images/image.jpg"
                    }
                ]
            }]
        }

        result = self.run_chunker(data)
        content_types = [
            chunk["content_type"]
            for chunk in result["chunks"]
        ]

        self.assertEqual(
            content_types,
            ["text", "table", "chart", "image"]
        )

    def test_image_only_equation_is_not_fabricated(self):

        result = self.run_chunker({
            "pages": [{
                "page_idx": 0,
                "blocks": [{
                    "type": "equation",
                    "bbox": [0, 0, 10, 10],
                    "content": "",
                    "image_source": "images/image-only-equation.jpg"
                }]
            }]
        })

        self.assertEqual(
            [chunk for chunk in result["chunks"]
             if chunk["content_type"] == "formula"],
            []
        )

    def test_business_analytics_has_nine_formula_chunks(self):

        if not BUSINESS_STRUCTURED_CONTENT.is_file():
            self.skipTest("Existing processed Business Analytics data is absent.")

        source = json.loads(
            BUSINESS_STRUCTURED_CONTENT.read_text(encoding="utf-8")
        )
        expected_formulas = [
            block["content"]
            for page in source["pages"]
            for block in page.get("blocks", [])
            if block.get("type") == "equation"
        ]

        result = self.run_chunker(source)
        formulas = [
            chunk for chunk in result["chunks"]
            if chunk["content_type"] == "formula"
        ]

        self.assertEqual(len(expected_formulas), 9)
        self.assertEqual(len(formulas), len(expected_formulas))
        self.assertEqual(
            [chunk["metadata"]["formula"] for chunk in formulas],
            expected_formulas
        )


if __name__ == "__main__":
    unittest.main()
