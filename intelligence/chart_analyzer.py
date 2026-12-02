import json
import re
from pathlib import Path

import ollama


class ChartAnalyzer:

    def __init__(self, model="qwen2.5vl:7b"):
        self.model = model

    # --------------------------------------------------
    # IMAGE LOADING
    # --------------------------------------------------

    def _load_image_paths(self, chart, document_dir):

        images = []

        for image_path in chart.get("image_paths", []):

            path = Path(image_path)

            if not path.is_absolute():
                path = document_dir / path

            if path.exists():
                images.append(str(path))
            else:
                print(f"Warning: Image not found: {path}")

        return images

    # --------------------------------------------------
    # TEXT EXTRACTION
    # --------------------------------------------------

    def _extract_context(self, chart):

        text = chart.get("text", [])
        footnotes = chart.get("footnotes", [])

        if isinstance(text, str):
            text = [text]

        if isinstance(footnotes, str):
            footnotes = [footnotes]

        return "\n".join(
            item.strip()
            for item in text + footnotes
            if isinstance(item, str) and item.strip()
        )

    # --------------------------------------------------
    # OLLAMA REQUEST
    # --------------------------------------------------

    def _ask_model(self, prompt, images=None):

        message = {
            "role": "user",
            "content": prompt
        }

        if images:
            message["images"] = images

        response = ollama.chat(
            model=self.model,
            format="json",
            messages=[message],
            options={
                "temperature": 0
            }
        )

        content = response["message"]["content"]

        return json.loads(content)

    # --------------------------------------------------
    # SAFE FIELD ACCESS
    # --------------------------------------------------

    @staticmethod
    def _ensure_list(data, key):

        if not isinstance(data.get(key), list):
            data[key] = []

    @staticmethod
    def _ensure_dict(data, key):

        if not isinstance(data.get(key), dict):
            data[key] = {}

    # --------------------------------------------------
    # VISUAL ANALYSIS
    # --------------------------------------------------

    def _visual_analysis(self, images):

        visual_prompt = """
You are an expert mathematical chart analysis system.

Analyze ONLY the chart image provided with this request.

You must treat this image as the ONLY source of information.

Do not use external context, document text, previous charts,
or assumptions to infer missing visual information.

IMPORTANT:

1. This is an independent chart.
2. Never transfer equations, values, constraints, or conclusions
   from another chart.
3. Never interpret axis tick labels as equations or boundaries.
4. A number such as 400 on an axis is NOT a line equation.
5. Only report a line as a constraint if an actual constraint
   line is visibly present in the chart.
6. Never invent equations or numerical values.
7. Do not assume that two visually similar lines have the same equation.
8. Distinguish constraint lines from objective-function lines.
9. Distinguish axis boundaries from actual constraints.
10. Exact values must be readable in the image.
11. Mark estimated values as approximate.
12. If information cannot be read, use null.
13. An equation does not establish an inequality direction.
14. Do not duplicate lines or constraints.
15. If two lines have the same equation, report them only once
    unless the image clearly shows distinct overlapping lines.

AXIS ANALYSIS:

Extract:
- Axis labels
- Units
- Visible minimum and maximum values

Do not confuse axis tick labels with line equations.

LINE ANALYSIS:

For each distinct visible line:

{
    "equation": null,
    "line_type": "unknown",
    "slope": null,
    "intercept": null,
    "evidence": "visible_line"
}

Allowed line_type:
- constraint
- objective
- trend
- axis_boundary
- unknown

CONSTRAINT ANALYSIS:

For each distinct constraint boundary:

{
    "equation": null,
    "expression": null,
    "operator": null,
    "value": null,
    "evidence": "visible_equation",
    "source": "image"
}

Only include actual constraint boundaries.

Do not include ordinary axis tick marks as constraints.

INEQUALITY ANALYSIS:

Only determine inequality direction if the shaded feasible side
is clearly visible or an inequality symbol is explicitly visible.

Allowed operators:
- <=
- >=
- <
- >
- null

Allowed evidence:
- visible_symbol
- visible_shading
- unknown

Do not assign an inequality operator based only on the
appearance of a line.

FEASIBLE REGION:

{
    "description": null,
    "boundary_conditions": [],
    "shading_side": null
}

INTERSECTION POINTS:

Extract visually identifiable intersection points.

{
    "x": null,
    "y": null,
    "value_status": "unknown",
    "evidence": "not_readable"
}

Allowed value_status:
- exact
- approximate
- unknown

Do not invent intersection coordinates.

OBJECTIVE FUNCTION:

Extract the objective function only if it is visible.

VISUAL CONCLUSION:

Describe only what can be established from the image.

UNCERTAINTIES:

List information that cannot be read or confidently identified.

Return ONLY valid JSON:

{
    "chart_type": null,
    "title": null,

    "x_axis": {
        "label": null,
        "unit": null,
        "range": null
    },

    "y_axis": {
        "label": null,
        "unit": null,
        "range": null
    },

    "data_points": [],

    "lines": [],

    "constraints": [],

    "inequalities": [],

    "feasible_region": {
        "description": null,
        "boundary_conditions": [],
        "shading_side": null
    },

    "objective_function": null,

    "intersection_points": [],

    "trends": [],

    "visual_conclusion": null,

    "uncertainties": [],

    "confidence": null
}
"""

        return self._ask_model(
            visual_prompt,
            images
        )

    # --------------------------------------------------
    # DOCUMENT CONCLUSION EXTRACTION
    # --------------------------------------------------

    def _extract_document_conclusion(self, context):

        if not context:
            return None

        patterns = [
            r"produce\s+([\d,]+)\s+(?:units?\s+of\s+)?product\s+X"
            r".*?(?:and|,)\s+([\d,]+)\s+(?:units?\s+of\s+)?product\s+Y",

            r"([\d,]+)\s+product\s+X"
            r".*?(?:and|,)\s+([\d,]+)\s+product\s+Y"
        ]

        for pattern in patterns:

            match = re.search(
                pattern,
                context,
                re.IGNORECASE | re.DOTALL
            )

            if match:

                x = int(match.group(1).replace(",", ""))
                y = int(match.group(2).replace(",", ""))

                return {
                    "x": x,
                    "y": y,
                    "value_status": "exact",
                    "source": "document_text",
                    "evidence": match.group(0)
                }

        return None

    # --------------------------------------------------
    # DOCUMENT PROFIT EXTRACTION
    # --------------------------------------------------

    def _extract_profit(self, context):

        if not context:
            return None

        patterns = [
            r"(?:profit|giving\s+a\s+profit\s+of)"
            r"\s*(?:of\s*)?£\s*([\d,]+(?:\.\d+)?)",

            r"£\s*([\d,]+(?:\.\d+)?)"
            r"\s*(?:profit)?"
        ]

        for pattern in patterns:

            match = re.search(
                pattern,
                context,
                re.IGNORECASE
            )

            if match:

                return {
                    "value": float(
                        match.group(1).replace(",", "")
                    ),
                    "currency": "GBP",
                    "source": "document_text",
                    "evidence": match.group(0)
                }

        return None

    # --------------------------------------------------
    # DEDUPLICATE ITEMS
    # --------------------------------------------------

    def _deduplicate(self, items, key_fields):

        if not isinstance(items, list):
            return []

        result = []
        seen = set()

        for item in items:

            if not isinstance(item, dict):
                continue

            key = tuple(
                str(item.get(field))
                .strip()
                .lower()
                if item.get(field) is not None
                else None
                for field in key_fields
            )

            if key in seen:
                continue

            seen.add(key)
            result.append(item)

        return result

    # --------------------------------------------------
    # NORMALIZE RESULT
    # --------------------------------------------------

    def _normalize_result(self, result):

        list_fields = [
            "data_points",
            "lines",
            "constraints",
            "inequalities",
            "intersection_points",
            "trends",
            "uncertainties",
            "conflicts"
        ]

        for field in list_fields:
            self._ensure_list(result, field)

        dict_fields = [
            "x_axis",
            "y_axis",
            "feasible_region"
        ]

        for field in dict_fields:
            self._ensure_dict(result, field)

        # Remove duplicate lines

        result["lines"] = self._deduplicate(
            result["lines"],
            ["equation", "line_type"]
        )

        # Remove duplicate constraints

        result["constraints"] = self._deduplicate(
            result["constraints"],
            ["equation", "expression", "operator", "value"]
        )

        # Remove duplicate inequalities

        result["inequalities"] = self._deduplicate(
            result["inequalities"],
            ["expression", "operator", "value"]
        )

        # Normalize inequality operators

        allowed_operators = [
            "<=",
            ">=",
            "<",
            ">",
            None
        ]

        for item in result["constraints"] + result["inequalities"]:

            if not isinstance(item, dict):
                continue

            if item.get("operator") not in allowed_operators:
                item["operator"] = None

        # Normalize data points

        for point in result["data_points"]:

            if not isinstance(point, dict):
                continue

            if point.get("value_status") not in [
                "exact",
                "approximate",
                "unknown"
            ]:
                point["value_status"] = "unknown"

        # Normalize intersection points

        for point in result["intersection_points"]:

            if not isinstance(point, dict):
                continue

            if point.get("value_status") not in [
                "exact",
                "approximate",
                "unknown"
            ]:
                point["value_status"] = "unknown"

        # Normalize confidence

        confidence = result.get("confidence")

        if (
            not isinstance(confidence, (int, float))
            or isinstance(confidence, bool)
            or not 0 <= confidence <= 1
        ):
            result["confidence"] = None

        return result

    # --------------------------------------------------
    # COMBINE VISUAL AND DOCUMENT DATA
    # --------------------------------------------------

    def _combine_analysis(self, visual_analysis, context):

        # This method does NOT call another LLM.
        # It combines the two sources deterministically.

        result = dict(visual_analysis)

        document_conclusion = (
            self._extract_document_conclusion(context)
        )

        profit = self._extract_profit(context)

        result["document_conclusion"] = document_conclusion

        result["document_profit"] = profit

        result["extracted_text"] = context

        # Create final conclusion only when document evidence
        # explicitly provides the solution.

        if document_conclusion:

            x = document_conclusion["x"]
            y = document_conclusion["y"]

            if profit:

                result["final_conclusion"] = (
                    f"The documented solution is to produce "
                    f"{x} units of product X and "
                    f"{y} units of product Y, "
                    f"giving a profit of "
                    f"{profit['currency']} "
                    f"{profit['value']:,.2f}."
                )

            else:

                result["final_conclusion"] = (
                    f"The documented solution is to produce "
                    f"{x} units of product X and "
                    f"{y} units of product Y."
                )

        else:

            result["final_conclusion"] = None

        return result

    # --------------------------------------------------
    # MAIN CHART ANALYSIS
    # --------------------------------------------------

    def analyze(self, chart, document_dir):

        document_dir = Path(document_dir)

        context = self._extract_context(chart)

        images = self._load_image_paths(
            chart,
            document_dir
        )

        if not images and not context:

            raise ValueError(
                "No chart image or extracted text available."
            )

        if images:

            print("  Step 1: Visual analysis...")

            visual_analysis = self._visual_analysis(
                images
            )

        else:

            visual_analysis = {
                "chart_type": None,
                "title": None,
                "x_axis": {},
                "y_axis": {},
                "data_points": [],
                "lines": [],
                "constraints": [],
                "inequalities": [],
                "feasible_region": {},
                "objective_function": None,
                "intersection_points": [],
                "trends": [],
                "visual_conclusion": None,
                "uncertainties": [],
                "confidence": None
            }

        print("  Step 2: Combining visual and document data...")

        final_analysis = self._combine_analysis(
            visual_analysis,
            context
        )

        final_analysis = self._normalize_result(
            final_analysis
        )

        # Metadata

        final_analysis["source"] = chart.get("source")

        final_analysis["source_page"] = chart.get("page")

        final_analysis["chart_index"] = chart.get("chart_index")

        final_analysis["image_paths"] = chart.get(
            "image_paths", []
        )

        final_analysis["analysis_status"] = "completed"

        return final_analysis

    # --------------------------------------------------
    # PROCESS ENTIRE DOCUMENT
    # --------------------------------------------------

    def analyze_document(self, document_dir):

        document_dir = Path(document_dir)

        charts_dir = document_dir / "charts"

        output_dir = document_dir / "chart_analysis"

        output_dir.mkdir(
            parents=True,
            exist_ok=True
        )

        chart_files = sorted(
            charts_dir.glob("chart_*.json")
        )

        results = []

        failed = 0

        for chart_file in chart_files:

            print(f"\nAnalyzing {chart_file.name}...")

            try:

                with open(
                    chart_file,
                    "r",
                    encoding="utf-8"
                ) as file:

                    chart = json.load(file)

                result = self.analyze(
                    chart,
                    document_dir
                )

                output_path = output_dir / chart_file.name

                with open(
                    output_path,
                    "w",
                    encoding="utf-8"
                ) as file:

                    json.dump(
                        result,
                        file,
                        ensure_ascii=False,
                        indent=4
                    )

                results.append(result)

                print(
                    f"Successfully analyzed page "
                    f"{result.get('source_page')}"
                )

            except Exception as error:

                failed += 1

                print(
                    f"Failed to analyze "
                    f"{chart_file.name}: {error}"
                )

        print("\n" + "=" * 50)

        print(f"Total charts: {len(chart_files)}")

        print(f"Successful: {len(results)}")

        print(f"Failed: {failed}")

        print("=" * 50)

        return results