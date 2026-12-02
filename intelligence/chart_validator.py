import re
from itertools import combinations


class ChartValidator:

    TOLERANCE = 1e-5

    # ==================================================
    # COEFFICIENT PARSER
    # ==================================================

    def _coefficient(self, value):

        if value in ("", "+"):
            return 1.0

        if value == "-":
            return -1.0

        return float(value)

    # ==================================================
    # LINEAR EXPRESSION PARSER
    # ==================================================

    def _parse_linear_side(self, expression):

        if not expression:
            return None

        expression = (
            str(expression)
            .replace(" ", "")
            .replace("−", "-")
            .replace("*", "")
        )

        if expression.startswith(("+", "-")):
            pass
        else:
            expression = "+" + expression

        terms = re.findall(
            r"[+-][^+-]+",
            expression
        )

        if not terms:
            return None

        a = 0.0
        b = 0.0
        constant = 0.0

        for term in terms:

            sign = 1.0

            if term.startswith("-"):
                sign = -1.0

            value = term[1:]

            if not value:
                continue

            if value.endswith("x"):

                coefficient = value[:-1]
                a += sign * self._coefficient(coefficient)

            elif value.endswith("y"):

                coefficient = value[:-1]
                b += sign * self._coefficient(coefficient)

            else:

                try:
                    constant += sign * float(value)

                except ValueError:
                    return None

        return a, b, constant

    def _parse_linear_expression(self, expression):

        result = self._parse_linear_side(expression)

        if result is None:
            return None

        a, b, _ = result

        return a, b

    # ==================================================
    # EQUATION PARSER
    # ==================================================

    def parse_equation(self, equation):

        if not equation:
            return None

        equation = (
            str(equation)
            .replace(" ", "")
            .replace("−", "-")
        )

        match = re.fullmatch(
            r"(.+)=([-+]?\d*\.?\d+)",
            equation
        )

        if not match:
            return None

        expression = match.group(1)
        constant = float(match.group(2))

        parsed = self._parse_linear_side(expression)

        if parsed is None:
            return None

        a, b, expression_constant = parsed

        constant -= expression_constant

        if (
            abs(a) < self.TOLERANCE
            and abs(b) < self.TOLERANCE
        ):
            return None

        if abs(b) < self.TOLERANCE:
            equation_type = "vertical"

        elif abs(a) < self.TOLERANCE:
            equation_type = "horizontal"

        else:
            equation_type = "linear"

        return {
            "a": a,
            "b": b,
            "c": constant,
            "type": equation_type,
            "equation": equation
        }

    # ==================================================
    # INTERSECTION
    # ==================================================

    def intersection(self, eq1, eq2):

        a1 = eq1["a"]
        b1 = eq1["b"]
        c1 = eq1["c"]

        a2 = eq2["a"]
        b2 = eq2["b"]
        c2 = eq2["c"]

        determinant = a1 * b2 - a2 * b1

        if abs(determinant) < self.TOLERANCE:
            return None

        x = (
            c1 * b2 - c2 * b1
        ) / determinant

        y = (
            a1 * c2 - a2 * c1
        ) / determinant

        return {
            "x": x,
            "y": y
        }

    # ==================================================
    # AXIS RANGE VALIDATION
    # ==================================================

    def inside_axis_range(self, point, x_range, y_range):

        if not isinstance(point, dict):
            return False

        x = point.get("x")
        y = point.get("y")

        if x is None or y is None:
            return False

        def normalize_range(axis_range):

            if isinstance(axis_range, dict):

                minimum = axis_range.get("min")
                maximum = axis_range.get("max")

            elif isinstance(axis_range, (list, tuple)):

                if len(axis_range) != 2:
                    raise ValueError(
                        f"Invalid axis range: {axis_range}"
                    )

                minimum, maximum = axis_range

            else:

                raise ValueError(
                    f"Unsupported axis range: {axis_range}"
                )

            if minimum is None or maximum is None:
                raise ValueError(
                    f"Axis range is incomplete: {axis_range}"
                )

            return float(minimum), float(maximum)

        x_min, x_max = normalize_range(x_range)
        y_min, y_max = normalize_range(y_range)

        x = float(x)
        y = float(y)

        return (
            x_min - self.TOLERANCE <= x <= x_max + self.TOLERANCE
            and
            y_min - self.TOLERANCE <= y <= y_max + self.TOLERANCE
        )

    # ==================================================
    # INEQUALITY PARSER
    # ==================================================

    def _parse_inequality(self, item):

        if not isinstance(item, dict):
            return None

        expression = item.get("expression")
        operator = item.get("operator")
        value = item.get("value")

        equation = item.get("equation")

        # Prefer an explicit inequality inside expression.

        source_expression = expression or equation

        if not source_expression:
            return None

        source_expression = (
            str(source_expression)
            .replace("−", "-")
            .replace("≤", "<=")
            .replace("≥", ">=")
            .replace(" ", "")
        )

        match = re.fullmatch(
            r"(.+?)(<=|>=|<|>)(.+)",
            source_expression
        )

        if match:

            left_expression = match.group(1)
            detected_operator = match.group(2)
            right_expression = match.group(3)

            left = self._parse_linear_side(
                left_expression
            )

            right = self._parse_linear_side(
                right_expression
            )

            if left is None or right is None:
                return None

            a1, b1, c1 = left
            a2, b2, c2 = right

            a = a1 - a2
            b = b1 - b2

            # a*x + b*y <= c

            c = c2 - c1

            operator = detected_operator

        else:

            # Expression without an embedded operator.
            # Example: 6x + 4y, operator <=, value 1700.

            if operator not in ("<=", ">=", "<", ">"):
                return None

            if value is None:
                return None

            parsed = self._parse_linear_side(
                source_expression
            )

            if parsed is None:
                return None

            a, b, expression_constant = parsed

            c = float(value) - expression_constant

        if (
            abs(a) < self.TOLERANCE
            and abs(b) < self.TOLERANCE
        ):
            return None

        return {
            "a": a,
            "b": b,
            "operator": operator,
            "value": c,
            "expression": source_expression,
            "source": item.get("source"),
            "evidence": item.get("evidence")
        }

    # ==================================================
    # INEQUALITY VALIDATION
    # ==================================================

    def _test_inequality(self, point, inequality):

        left_side = (
            inequality["a"] * point["x"]
            + inequality["b"] * point["y"]
        )

        right_side = inequality["value"]

        operator = inequality["operator"]

        if operator == "<=":

            satisfied = (
                left_side <= right_side + self.TOLERANCE
            )

        elif operator == ">=":

            satisfied = (
                left_side >= right_side - self.TOLERANCE
            )

        elif operator == "<":

            satisfied = (
                left_side < right_side - self.TOLERANCE
            )

        else:

            satisfied = (
                left_side > right_side + self.TOLERANCE
            )

        return {
            "expression": inequality["expression"],
            "operator": operator,
            "value": right_side,
            "calculated_left_side": left_side,
            "satisfied": satisfied,
            "source": inequality["source"],
            "evidence": inequality["evidence"]
        }

    # ==================================================
    # VALIDATE
    # ==================================================

    def validate(self, analysis):

        result = {
            "parsed_equations": [],
            "parsed_inequalities": [],
            "unknown_inequality_direction_count": 0,
            "calculated_intersections": [],
            "intersections_inside_axis_range": [],
            "feasible_vertices_from_extracted_data": [],
            "document_conclusion_validation": None
        }

        # ----------------------------------------------
        # 1. PARSE EQUATIONS
        # ----------------------------------------------

        equations = []
        seen_equations = set()

        for line in analysis.get("lines", []):

            if not isinstance(line, dict):
                continue

            equation = self.parse_equation(
                line.get("equation")
            )

            if equation is None:
                continue

            key = (
                equation["a"],
                equation["b"],
                equation["c"]
            )

            if key not in seen_equations:

                seen_equations.add(key)
                equations.append(equation)

        result["parsed_equations"] = equations

        # ----------------------------------------------
        # 2. PARSE CONSTRAINTS
        # ----------------------------------------------

        inequalities = []
        seen_inequalities = set()

        constraints = analysis.get("constraints", [])

        for item in constraints:

            if not isinstance(item, dict):
                continue

            inequality = self._parse_inequality(item)

            if inequality is None:
                continue

            key = (
                inequality["a"],
                inequality["b"],
                inequality["operator"],
                inequality["value"]
            )

            if key not in seen_inequalities:

                seen_inequalities.add(key)
                inequalities.append(inequality)

        result["parsed_inequalities"] = inequalities

        # ----------------------------------------------
        # 3. UNKNOWN DIRECTIONS
        # ----------------------------------------------

        unknown_count = 0

        for item in constraints:

            if not isinstance(item, dict):
                continue

            has_equation = bool(
                item.get("equation")
                or item.get("expression")
            )

            has_operator = item.get("operator") in (
                "<=", ">=", "<", ">"
            )

            if has_equation and not has_operator:
                unknown_count += 1

        result["unknown_inequality_direction_count"] = (
            unknown_count
        )

        # ----------------------------------------------
        # 4. AXIS RANGES
        # ----------------------------------------------

        x_axis = analysis.get("x_axis") or {}
        y_axis = analysis.get("y_axis") or {}

        x_range = x_axis.get(
            "range",
            [0, float("inf")]
        )

        y_range = y_axis.get(
            "range",
            [0, float("inf")]
        )

        # ----------------------------------------------
        # 5. CALCULATE INTERSECTIONS
        # ----------------------------------------------

        intersections = []

        for eq1, eq2 in combinations(equations, 2):

            point = self.intersection(eq1, eq2)

            if point is None:
                continue

            checks = [
                self._test_inequality(point, inequality)
                for inequality in inequalities
            ]

            satisfies_all = all(
                check["satisfied"]
                for check in checks
            )

            inside = self.inside_axis_range(
                point,
                x_range,
                y_range
            )

            if not inequalities:

                feasibility_status = "unknown"

            elif satisfies_all:

                feasibility_status = (
                    "satisfies_all_extracted_inequalities"
                )

            else:

                feasibility_status = "infeasible"

            point_result = {
                "x": round(point["x"], 8),
                "y": round(point["y"], 8),
                "source_equations": [
                    eq1["equation"],
                    eq2["equation"]
                ],
                "inside_axis_range": inside,
                "inequality_checks": checks,
                "feasibility_status": feasibility_status
            }

            duplicate = any(
                abs(existing["x"] - point_result["x"])
                < self.TOLERANCE

                and

                abs(existing["y"] - point_result["y"])
                < self.TOLERANCE

                for existing in intersections
            )

            if not duplicate:
                intersections.append(point_result)

        result["calculated_intersections"] = intersections

        # ----------------------------------------------
        # 6. INTERSECTIONS INSIDE AXIS RANGE
        # ----------------------------------------------

        result["intersections_inside_axis_range"] = [
            point
            for point in intersections
            if point["inside_axis_range"]
        ]

        # ----------------------------------------------
        # 7. FEASIBLE VERTICES
        # ----------------------------------------------

        result["feasible_vertices_from_extracted_data"] = [
            {
                "x": point["x"],
                "y": point["y"]
            }
            for point in intersections
            if (
                point["inside_axis_range"]
                and
                point["feasibility_status"]
                == "satisfies_all_extracted_inequalities"
            )
        ]

        # ----------------------------------------------
        # 8. DOCUMENT CONCLUSION VALIDATION
        # ----------------------------------------------

        conclusion = analysis.get("document_conclusion")

        if isinstance(conclusion, dict):

            x = conclusion.get("x")
            y = conclusion.get("y")

            if x is not None and y is not None:

                point = {
                    "x": float(x),
                    "y": float(y)
                }

                inside = self.inside_axis_range(
                    point,
                    x_range,
                    y_range
                )

                checks = [
                    self._test_inequality(point, inequality)
                    for inequality in inequalities
                ]

                if not inside:

                    status = "outside_axis_range"

                elif not inequalities:

                    status = (
                        "not_validated_no_known_inequalities"
                    )

                elif all(
                    check["satisfied"]
                    for check in checks
                ):

                    status = (
                        "satisfies_all_extracted_inequalities"
                    )

                else:

                    status = "violates_known_inequalities"

                result["document_conclusion_validation"] = {
                    "point": point,
                    "inside_axis_range": inside,
                    "inequality_checks": checks,
                    "known_inequality_count": len(inequalities),
                    "unknown_inequality_direction_count": unknown_count,
                    "validation_status": status
                }

        return result