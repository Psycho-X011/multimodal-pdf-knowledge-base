import json
from pathlib import Path


class ChartExtractor:

    def extract(self, document_dir, source_name):

        document_dir = Path(document_dir)

        json_path = document_dir / "middle_json.json"

        with open(json_path, "r", encoding="utf-8") as file:
            data = json.load(file)

        output_dir = document_dir / "charts"
        output_dir.mkdir(parents=True, exist_ok=True)

        charts = []
        chart_index = 0

        for page in data.get("pages", []):

            for block in page.get("blocks", []):

                if block.get("type") != "chart":
                    continue

                chart = {
                    "source": source_name,
                    "page": page.get("page_idx"),
                    "chart_index": chart_index,
                    "bbox": block.get("bbox"),
                    "image_paths": [],
                    "footnotes": [],
                    "text": [],
                    "raw_content": block.get("content", [])
                }

                self.process_content(
                    block.get("content", []),
                    chart
                )

                chart["image_paths"] = list(
                    dict.fromkeys(chart["image_paths"])
                )

                chart["text"] = list(
                    dict.fromkeys(chart["text"])
                )

                output_path = output_dir / f"chart_{chart_index}.json"

                with open(output_path, "w", encoding="utf-8") as file:
                    json.dump(
                        chart,
                        file,
                        ensure_ascii=False,
                        indent=4
                    )

                charts.append(chart)

                print(
                    f"Chart {chart_index} extracted "
                    f"(page {chart['page']})"
                )

                chart_index += 1

        # Remove outdated files

        for old_file in output_dir.glob("chart_*.json"):

            try:
                old_index = int(old_file.stem.split("_")[-1])
            except ValueError:
                continue

            if old_index >= chart_index:
                old_file.unlink()

        print(f"\nTotal charts extracted: {chart_index}")

        return charts

    def process_content(self, obj, chart):

        if isinstance(obj, dict):

            block_type = obj.get("type")

            # Extract chart image
            image_path = obj.get("image_path")

            if image_path:
                chart["image_paths"].append(image_path)

            # Extract text content
            content = obj.get("content")

            if isinstance(content, str) and content.strip():

                if block_type == "chart_footnote":
                    chart["footnotes"].append(content.strip())

                elif block_type == "text":
                    chart["text"].append(content.strip())

            # Process nested content
            if isinstance(content, (dict, list)):
                self.process_content(content, chart)

            for key, value in obj.items():

                if key != "content":
                    self.process_content(value, chart)

        elif isinstance(obj, list):

            for item in obj:
                self.process_content(item, chart)