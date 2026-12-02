import re
from bs4 import BeautifulSoup


class TableProcessor:

    def process_table(self, html):

        if not html or not isinstance(html, str):
            return self.empty_result()

        soup = BeautifulSoup(html, "html.parser")
        table = soup.find("table")

        if table is None:
            return self.empty_result()

        raw_rows = []

        for tr in table.find_all("tr"):

            if tr.find_parent("table") is not table:
                continue

            cells = []

            for cell in tr.find_all(["td", "th"], recursive=False):

                cells.append({
                    "text": cell.get_text(separator=" ", strip=True),
                    "colspan": self.safe_int(cell.get("colspan", 1)),
                    "rowspan": self.safe_int(cell.get("rowspan", 1)),
                    "tag": cell.name,
                    "is_header": cell.name == "th"
                })

            if cells:
                raw_rows.append(cells)

        matrix = self.build_matrix(raw_rows)

        header_candidates = self.find_header_candidates(raw_rows)

        return {
            "headers": [],
            "header_candidates": header_candidates,
            "raw_rows": raw_rows,
            "matrix": matrix,
            "row_count": len(raw_rows),
            "column_count": max(
                (len(row) for row in matrix),
                default=0
            )
        }

    @staticmethod
    def empty_result():

        return {
            "headers": [],
            "header_candidates": [],
            "raw_rows": [],
            "matrix": [],
            "row_count": 0,
            "column_count": 0
        }

    @staticmethod
    def safe_int(value):

        try:
            number = int(value)
            return number if number > 0 else 1

        except (TypeError, ValueError):
            return 1

    def build_matrix(self, raw_rows):

        grid = []

        def ensure_row(row_index):

            while len(grid) <= row_index:
                grid.append([])

        def ensure_column(row, column_index):

            while len(row) <= column_index:
                row.append(None)

        for row_index, cells in enumerate(raw_rows):

            ensure_row(row_index)
            column_index = 0

            for cell in cells:

                current_row = grid[row_index]

                # Skip columns occupied by rowspan
                while (
                    column_index < len(current_row)
                    and current_row[column_index] is not None
                ):
                    column_index += 1

                colspan = self.safe_int(cell.get("colspan", 1))
                rowspan = self.safe_int(cell.get("rowspan", 1))

                for row_offset in range(rowspan):

                    target_row_index = row_index + row_offset

                    ensure_row(target_row_index)

                    target_row = grid[target_row_index]

                    for column_offset in range(colspan):

                        target_column_index = (
                            column_index + column_offset
                        )

                        ensure_column(
                            target_row,
                            target_column_index
                        )

                        if row_offset == 0 and column_offset == 0:

                            target_row[target_column_index] = {
                                "text": cell["text"],
                                "origin_row": row_index,
                                "origin_column": column_index,
                                "covered_by_origin": None
                            }

                        else:

                            target_row[target_column_index] = {
                                "text": cell["text"],
                                "origin_row": row_index,
                                "origin_column": column_index,
                                "covered_by_origin": [
                                    row_index,
                                    column_index
                                ]
                            }

                column_index += colspan

        width = max(
            (len(row) for row in grid),
            default=0
        )

        matrix = []

        for row in grid:

            normalized_row = []

            for cell in row:

                if cell is None:

                    normalized_row.append({
                        "text": "",
                        "origin_row": None,
                        "origin_column": None,
                        "covered_by_origin": None
                    })

                else:
                    normalized_row.append(cell)

            while len(normalized_row) < width:

                normalized_row.append({
                    "text": "",
                    "origin_row": None,
                    "origin_column": None,
                    "covered_by_origin": None
                })

            matrix.append(normalized_row)

        return matrix

    def find_header_candidates(self, raw_rows):

        candidates = []

        if not raw_rows:
            return candidates

        first_row = raw_rows[0]

        first_row_text = " ".join(
            cell["text"] for cell in first_row
        )

        has_th = any(
            cell["is_header"]
            for cell in first_row
        )

        if has_th:

            candidates.append({
                "row_index": 0,
                "reason": "contains_th_cells",
                "confidence": "high"
            })

            return candidates

        has_merged_cells = any(
            cell["colspan"] > 1 or cell["rowspan"] > 1
            for cell in first_row
        )

        has_numbers = bool(
            re.search(r"\d", first_row_text)
        )

        has_labels = (
            len(first_row) >= 2
            and all(cell["text"].strip() for cell in first_row)
        )

        if has_labels and not has_merged_cells and not has_numbers:

            candidates.append({
                "row_index": 0,
                "reason": "first_row_looks_like_column_labels",
                "confidence": "low"
            })

        return candidates