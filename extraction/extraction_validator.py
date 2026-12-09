"""Deterministic comparison and safety checks for extractor outputs."""

from __future__ import annotations

import re
from collections import Counter
from typing import Any


FORMULA_OPERATOR_PATTERN = re.compile(r"(?:=|\\frac|\\sum|\\int|\^|_)")


def _content_key(item: dict[str, Any]) -> tuple[str, int, str]:
    content = " ".join(str(item.get("content", "")).split()).lower()
    return item.get("type", "unknown"), int(item.get("page", 1)), content


def validate_formula(item: dict[str, Any]) -> dict[str, Any]:
    """Classify formula evidence without inventing missing LaTeX."""

    content = item.get("content") or ""
    if not content:
        return {
            "valid": False,
            "status": "image_only_or_empty",
            "original_image": item.get("image_source") or item.get("image"),
            "latex": None,
        }
    if not FORMULA_OPERATOR_PATTERN.search(content):
        return {
            "valid": False,
            "status": "malformed_or_unverified",
            "original_image": item.get("image_source") or item.get("image"),
            "latex": content,
        }
    return {
        "valid": True,
        "status": "extracted",
        "original_image": item.get("image_source") or item.get("image"),
        "latex": content,
    }


def compare_extractions(
    first: dict[str, Any],
    second: dict[str, Any],
) -> dict[str, Any]:
    """Compare normalized candidates while preserving conflicting evidence."""

    first_keys = Counter(_content_key(item) for item in first.get("blocks", []))
    second_keys = Counter(_content_key(item) for item in second.get("blocks", []))
    missing_in_second = list((first_keys - second_keys).elements())
    missing_in_first = list((second_keys - first_keys).elements())
    formula_checks = [
        validate_formula(item)
        for candidate in (first, second)
        for item in candidate.get("blocks", [])
        if item.get("type") == "formula"
    ]
    def coverage(candidate):
        blocks = candidate.get("blocks", [])
        by_type = Counter(item.get("type", "unknown") for item in blocks)
        by_page = Counter(int(item.get("page", 1)) for item in blocks)
        return {
            "pages": sorted(by_page),
            "page_count": len(by_page),
            "blocks_by_type": dict(sorted(by_type.items())),
            "visual_blocks": sum(1 for item in blocks if item.get("type") in {"image", "diagram"}),
            "formula_blocks": by_type.get("formula", 0),
            "table_blocks": by_type.get("table", 0),
            "diagram_blocks": sum(1 for item in blocks if item.get("type") == "diagram" or item.get("visual_kind") == "diagram"),
        }

    first_coverage = coverage(first)
    second_coverage = coverage(second)
    return {
        "extractors": [first.get("extractor"), second.get("extractor")],
        "first_block_count": sum(first_keys.values()),
        "second_block_count": sum(second_keys.values()),
        "missing_in_second": missing_in_second,
        "missing_in_first": missing_in_first,
        "duplicate_keys_first": [key for key, count in first_keys.items() if count > 1],
        "duplicate_keys_second": [key for key, count in second_keys.items() if count > 1],
        "formula_checks": formula_checks,
        "first_coverage": first_coverage,
        "second_coverage": second_coverage,
        "pages_only_in_first": sorted(set(first_coverage["pages"]) - set(second_coverage["pages"])),
        "pages_only_in_second": sorted(set(second_coverage["pages"]) - set(first_coverage["pages"])),
        "has_conflict": bool(missing_in_first or missing_in_second),
    }


def preserve_image_only_formula(item: dict[str, Any]) -> dict[str, Any]:
    """Return an explicit uncertain candidate for later Math OCR/VLM review."""

    return {
        "type": "formula",
        "content": "",
        "latex": None,
        "status": "unverified_image_only",
        "image_source": item.get("image_source") or item.get("image"),
        "provenance": item.get("provenance") or item.get("extractor"),
        "requires_math_ocr": True,
    }
