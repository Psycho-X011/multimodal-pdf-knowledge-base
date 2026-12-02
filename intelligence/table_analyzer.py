import re

class TableAnalyzer:

    def analyze(self, table):

        matrix = table.get("matrix", [])

        if not matrix:
            return self.empty_result()

        headers = self.detect_headers(
            table.get("header_candidates", []),
            matrix
        )

        row_types = self.classify_rows(
            matrix,
            headers
        )

        data_rows = [
            row
            for index, row in enumerate(matrix)
            if row_types[index] == "data"
        ]

        return {
            "headers": headers,
            "row_types": row_types,
            "data_rows": data_rows,
            "row_count": len(matrix),
            "column_count": table.get("column_count", 0)
        }

    @staticmethod
    def empty_result():

        return {
            "headers": [],
            "row_types": [],
            "data_rows": [],
            "row_count": 0,
            "column_count": 0
        }

    def detect_headers(self, candidates, matrix):

        if not candidates:
            return []

        row_index = candidates[0]["row_index"]

        return [
            cell["text"].strip()
            for cell in matrix[row_index]
        ]

    def classify_rows(self, matrix, headers):

        row_types = []

        for index, row in enumerate(matrix):

            texts = [
                cell["text"].strip()
                for cell in row
            ]

            non_empty = [
                text for text in texts if text
            ]

            if not non_empty:
                row_types.append("empty")
                continue

            if headers and index == 0:
                row_types.append("header")
                continue

            # Detect merged section titles
            merged_cells = [
                cell for cell in row
                if cell.get("covered_by_origin") is not None
            ]

            if (
                merged_cells
                and len(set(non_empty)) == 1
            ):
                row_types.append("section_title")
                continue

            # Detect rows containing actual numeric values
            numeric_count = sum(
                bool(
                    re.fullmatch(
                        r"[-+]?\d*\.?\d+%?",
                        text.replace(",", "")
                    )
                )
                for text in non_empty
            )

            if numeric_count >= 2:
                row_types.append("data")
                continue

            # Table of contents: number in first column,
            # description in second column.
            if (
                len(non_empty) >= 2
                and re.fullmatch(r"\d+", texts[0])
            ):
                row_types.append("data")
                continue

            # Rows with multiple meaningful cells
            if len(non_empty) >= 2:
                row_types.append("data")
                continue

            row_types.append("text")

        return row_types