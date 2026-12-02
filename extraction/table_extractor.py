from pathlib import Path
import csv
import json

import pdfplumber


class TableExtractor:
    def __init__(self, pdf_path, output_dir):
        self.pdf_path = Path(pdf_path)
        self.output_dir = Path(output_dir)

        self.json_dir = self.output_dir / "tables" / "json"
        self.csv_dir = self.output_dir / "tables" / "csv"

        self.json_dir.mkdir(parents=True, exist_ok=True)
        self.csv_dir.mkdir(parents=True, exist_ok=True)

        self.skipped_count = 0

    @staticmethod
    def clean_table(table):
        cleaned_rows = []

        for row in table:
            cleaned_row = [
                cell.strip() if isinstance(cell, str) else ""
                for cell in row
            ]

            if any(cleaned_row):
                cleaned_rows.append(cleaned_row)

        return cleaned_rows
    @staticmethod
    def remove_edge_paragraphs(table, min_text_length=80):
        rows = list(table)

        def is_edge_paragraph(row):
            non_empty_cells = [
                cell.strip()
                for cell in row
                if isinstance(cell, str) and cell.strip()
            ]

            return (
                len(non_empty_cells) == 1
                and len(non_empty_cells[0]) >= min_text_length
            )

        while rows and is_edge_paragraph(rows[0]):
            rows.pop(0)

        while rows and is_edge_paragraph(rows[-1]):
            rows.pop()

        return rows
    @staticmethod
    def is_valid_table(table):
        # At least two rows
        if not table or len(table) < 2:
            return False

        # At least two columns
        column_count = max(len(row) for row in table)

        if column_count < 2:
            return False

        # Count non-empty cells
        non_empty_cells = sum(
            1
            for row in table
            for cell in row
            if isinstance(cell, str) and cell.strip()
        )

        if non_empty_cells < 4:
            return False

        # At least two rows must contain multiple cells
        rows_with_multiple_cells = sum(
            1
            for row in table
            if sum(
                1
                for cell in row
                if isinstance(cell, str) and cell.strip()
            ) >= 2
        )

        return rows_with_multiple_cells >= 2

    def extract(self):
        if not self.pdf_path.exists():
            raise FileNotFoundError(
                f"PDF not found: {self.pdf_path}"
            )

        extracted_tables = []
        self.skipped_count = 0

        with pdfplumber.open(self.pdf_path) as pdf:

            for page_number, page in enumerate(pdf.pages, start=1):

                # tables = page.extract_tables()
                table_settings = {
                    "vertical_strategy": "lines",
                    "horizontal_strategy": "lines",
                    "snap_tolerance": 3,
                    "join_tolerance": 3,
                    "intersection_tolerance": 3,
                }

                tables = page.extract_tables(
                    table_settings=table_settings
                )
        
                for table_number, table in enumerate(tables, start=1):

                    cleaned_table = self.clean_table(table)
                    cleaned_table = self.remove_edge_paragraphs(cleaned_table)

                    if not self.is_valid_table(cleaned_table):
                        self.skipped_count += 1
                        print(
                            f"Skipped text box/candidate "
                            f"on page {page_number}"
                        )
                        continue

                    extracted_tables.append({
                        "page_number": page_number,
                        "table_number": table_number,
                        "row_count": len(cleaned_table),
                        "column_count": max(
                            len(row) for row in cleaned_table
                        ),
                        "data": cleaned_table,
                    })

        return extracted_tables

    def save(self, tables):

        for table in tables:

            page_number = table["page_number"]
            table_number = table["table_number"]

            filename = (
                f"page_{page_number}_table_{table_number}"
            )

            json_path = self.json_dir / f"{filename}.json"
            csv_path = self.csv_dir / f"{filename}.csv"

            with json_path.open("w", encoding="utf-8") as file:
                json.dump(
                    table,
                    file,
                    ensure_ascii=False,
                    indent=4
                )

            with csv_path.open(
                "w",
                encoding="utf-8-sig",
                newline=""
            ) as file:

                writer = csv.writer(file)
                writer.writerows(table["data"])

        return len(tables)

    def process(self):

        print("\nStarting table extraction...\n")

        tables = self.extract()
        saved_count = self.save(tables)

        print(
            f"Found {saved_count} valid tables."
        )

        print(
            f"Skipped {self.skipped_count} non-table candidates."
        )

        print(f"JSON output: {self.json_dir}")
        print(f"CSV output: {self.csv_dir}")

        return tables