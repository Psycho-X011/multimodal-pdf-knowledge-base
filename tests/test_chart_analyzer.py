import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from intelligence.chart_validator import ChartValidator
from intelligence.chart_analyzer import ChartAnalyzer

from pathlib import Path
from intelligence.chart_validator import ChartValidator

validator = ChartValidator()

from intelligence.chart_analyzer import ChartAnalyzer

document_dir = Path(
    "data/processed/pdf/"
    "Key_Business_Analytics_The_60+_Tools_Every_Manager_Needs_to_Turn"
)

analyzer = ChartAnalyzer()

results = analyzer.analyze_document(document_dir)

print("\nCHART ANALYSIS RESULTS")
print("=" * 60)

for result in results:

    print("\nPage:", result.get("source_page"))
    print("Chart type:", result.get("chart_type"))
    print("Title:", result.get("title"))

    print("X-axis:", result.get("x_axis"))
    print("Y-axis:", result.get("y_axis"))

    print("\nData points:")
    for point in result.get("data_points", []):
        print(" ", point)

    print("\nLines:")
    for line in result.get("lines", []):
        print(" ", line)

    print("\nConstraints:")
    for constraint in result.get("constraints", []):
        print(" ", constraint)

    print("\nFeasible region:")
    print(result.get("feasible_region"))

    print("\nTrends:")
    for trend in result.get("trends", []):
        print(" ", trend)

    print("\nVisual conclusion:")
    print(result.get("visual_conclusion"))

    print("\nDocument conclusion:")
    print(result.get("document_conclusion"))

    print("\nFinal conclusion:")
    print(result.get("final_conclusion"))

    print("\nUncertainties:")
    for item in result.get("uncertainties", []):
        print(" ", item)

    print("\nConflicts:")
    for item in result.get("conflicts", []):
        print(" ", item)

    print("\nConfidence:", result.get("confidence"))

    print("\nMATHEMATICAL VALIDATION")
    print("=" * 40)

    validation = validator.validate(result)

    print("\nParsed equations:")
    for equation in validation["parsed_equations"]:
        print(equation)

    print("\nCalculated intersections:")
    for point in validation["calculated_intersections"]:
        print(point)

    print("\nDocument conclusion validation:")
    print(validation["document_conclusion_validation"])

    print("-" * 60)