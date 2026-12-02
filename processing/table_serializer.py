import json
from pathlib import Path


class TableSerializer:

    def serialize(
        self,
        table,
        analysis,
        page_number,
        table_index,
        source
    ):

        matrix = table.get("matrix", [])
        row_types = analysis.get("row_types", [])

        rows = []

        for index, row in enumerate(matrix):

            rows.append({
                "row_index": index,
                "row_type": row_types[index],
                "cells": [
                    {
                        "text": cell.get("text", ""),
                        "origin_row": cell.get("origin_row"),
                        "origin_column": cell.get("origin_column"),
                        "covered_by_origin": cell.get(
                            "covered_by_origin"
                        )
                    }
                    for cell in row
                ]
            })

        return {
            "source": source,
            "page": page_number,
            "table_index": table_index,
            "headers": analysis.get("headers", []),
            "row_count": table.get("row_count", 0),
            "column_count": table.get("column_count", 0),
            "rows": rows
        }

    def save(self, data, output_path):

        output_path = Path(output_path)

        output_path.parent.mkdir(
            parents=True,
            exist_ok=True
        )

        with open(
            output_path,
            "w",
            encoding="utf-8"
        ) as file:

            json.dump(
                data,
                file,
                ensure_ascii=False,
                indent=4
            )

        return output_path