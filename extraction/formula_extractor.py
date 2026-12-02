import json
import re
from pathlib import Path

import pymupdf


class FormulaExtractor:

    def __init__(self, pdf_path, output_dir):

        self.pdf_path = Path(pdf_path)
        self.output_dir = Path(output_dir)

        self.metadata_dir = self.output_dir / "metadata"
        self.metadata_dir.mkdir(parents=True, exist_ok=True)

    # -----------------------------------------
    # 1. Formula Detection
    # -----------------------------------------

    @staticmethod
    def is_formula(text):

        text = " ".join(text.split()).strip()

        if not text or len(text) > 250:
            return False

        lowered = text.lower()

        # Reject URLs and web query parameters
        if (
            any(token in lowered for token in (
                "http://", "https://", "www.", "doi:"
            ))
            or "&" in text
            or re.search(r"\b(id|itc|utm_[a-z_]+)\s*=", lowered)
        ):
            return False

        if len(text.split()) > 14:
            return False

        # Mathematical symbols
        math_symbols = (
            "∫", "∑", "√", "∏", "∞", "∂", "∇",
            "∆", "≈", "≠", "≤", "≥", "±", "×",
            "÷", "∝", "α", "β", "γ", "θ", "λ",
            "μ", "π", "σ", "ω", "Ω", "φ", "δ",
            "ρ", "∈", "∉", "∩", "∪", "∀", "∃",
            "→", "↔"
        )

        if any(symbol in text for symbol in math_symbols):
            return True

        # LaTeX patterns
        latex_patterns = (
            r"\\frac\s*\{",
            r"\\sqrt\s*\{",
            r"\\sum\b",
            r"\\int\b",
            r"\\lim\b",
            r"\\begin\s*\{"
        )

        if any(re.search(p, text) for p in latex_patterns):
            return True

        # Equality-based formulas
        if "=" in text:

            if text.count("=") != 1:
                return False

            left, right = text.split("=", 1)

            left = left.strip()
            right = right.strip()

            if not left or not right:
                return False

            # Only mathematical characters allowed
            valid_pattern = r"[A-Za-z0-9_().\[\]{}+*/^\-]+"

            if not re.fullmatch(valid_pattern, left):
                return False

            if not re.fullmatch(valid_pattern, right):
                return False

            # Require numerical or mathematical evidence
            if not re.search(r"\d|[+*/^()]", text):
                return False

            return True

        # Algebraic expressions without equality
        expression_patterns = (
            r"\b\d+\s*[A-Za-z]\s*[+*/^]",
            r"\b[A-Za-z]\s*[+*/^]\s*[A-Za-z0-9]",
            r"\b[A-Za-z]\s*\^\s*\d+"
        )

        return any(
            re.search(pattern, text)
            for pattern in expression_patterns
        )

    # -----------------------------------------
    # 2. Extract Formula Lines
    # -----------------------------------------

    def extract(self):

        document = pymupdf.open(self.pdf_path)

        formula_lines = []

        try:

            for page_index, page in enumerate(document):

                page_number = page_index + 1

                page_data = page.get_text("dict")

                for block in page_data["blocks"]:

                    if "lines" not in block:
                        continue

                    for line in block["lines"]:

                        spans = line.get("spans", [])

                        text = "".join(
                            span.get("text", "")
                            for span in spans
                        ).strip()

                        if self.is_formula(text):

                            formula_lines.append({
                                "content": text,
                                "page": page_number,
                                "bbox": {
                                    "x0": line["bbox"][0],
                                    "y0": line["bbox"][1],
                                    "x1": line["bbox"][2],
                                    "y1": line["bbox"][3]
                                }
                            })

        finally:
            document.close()

        return self.group_formula_lines(formula_lines)

    # -----------------------------------------
    # 3. Formula Grouping
    # -----------------------------------------

    @staticmethod
    def can_group(previous, current):

        a = previous["bbox"]
        b = current["bbox"]

        previous_height = max(
            1,
            a["y1"] - a["y0"]
        )

        current_height = max(
            1,
            b["y1"] - b["y0"]
        )

        vertical_gap = b["y0"] - a["y1"]

        max_gap = max(
            previous_height,
            current_height
        ) * 1.5

        if vertical_gap < -2 or vertical_gap > max_gap:
            return False

        overlap = min(
            a["x1"], b["x1"]
        ) - max(
            a["x0"], b["x0"]
        )

        min_width = max(
            1,
            min(
                a["x1"] - a["x0"],
                b["x1"] - b["x0"]
            )
        )

        aligned = abs(
            a["x0"] - b["x0"]
        ) <= 18

        return overlap / min_width >= 0.25 or aligned

    def group_formula_lines(self, lines):

        if not lines:
            return []

        lines.sort(
            key=lambda item: (
                item["page"],
                item["bbox"]["y0"],
                item["bbox"]["x0"]
            )
        )

        groups = []

        for line in lines:

            if groups:

                previous = groups[-1][-1]

                if (
                    line["page"] == previous["page"]
                    and self.can_group(previous, line)
                ):

                    groups[-1].append(line)
                    continue

            groups.append([line])

        results = []

        for group in groups:

            x0 = min(
                item["bbox"]["x0"]
                for item in group
            )

            y0 = min(
                item["bbox"]["y0"]
                for item in group
            )

            x1 = max(
                item["bbox"]["x1"]
                for item in group
            )

            y1 = max(
                item["bbox"]["y1"]
                for item in group
            )

            results.append({
                "content_type": "formula",
                "source": self.pdf_path.name,
                "page": group[0]["page"],
                "content": " ".join(
                    item["content"]
                    for item in group
                ),
                "format": "text",
                "line_count": len(group),
                "bbox": {
                    "x0": x0,
                    "y0": y0,
                    "x1": x1,
                    "y1": y1
                }
            })

        return results

    # -----------------------------------------
    # 4. Save Results
    # -----------------------------------------

    def process(self):

        formulas = self.extract()

        output_file = (
            self.metadata_dir / "formulas.json"
        )

        with open(
            output_file,
            "w",
            encoding="utf-8"
        ) as file:

            json.dump(
                formulas,
                file,
                ensure_ascii=False,
                indent=4
            )

        print(
            f"Extracted {len(formulas)} formula candidates."
        )

        print(
            f"Formula metadata saved to: {output_file}"
        )

        return formulas