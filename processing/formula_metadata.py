"""Deterministic, provenance-aware metadata for formula retrieval.

The fields produced here are search aids only.  ``formula_exact`` is never
rewritten and no normalized expression is treated as mathematically
equivalent to another expression.
"""

from __future__ import annotations

import re
import unicodedata
from hashlib import sha256


PERSIAN_ENGLISH_TERMS = {
    "فرمول": "formula", "معادله": "equation", "متغیر": "variable",
    "متغیرها": "variables", "فرض": "assumption", "فرض‌ها": "assumptions",
    "واحد": "unit", "واحدها": "units", "بخش": "section", "قسمت": "section",
    "رابطه": "relationship", "همبستگی": "correlation", "رگرسیون": "regression",
    "ضریب": "coefficient", "پیرسون": "pearson", "ضریب همبستگی": "correlation coefficient",
    "قیمت": "price", "فروش": "sales", "تعداد": "count", "میانگین": "mean",
    "مجموع": "sum", "مربع": "squared", "وابسته": "dependent", "پیش‌بین": "predictor",
}


def normalize_search_text(value: str) -> str:
    """Normalize Unicode/search spelling without applying algebraic rewrites."""
    value = unicodedata.normalize("NFKC", str(value or "")).casefold()
    value = value.translate(str.maketrans("يك٠١٢٣٤٥٦٧٨٩۰۱۲۳۴۵۶۷۸۹", "یک01234567890123456789"))
    value = re.sub(r"[\u064b-\u065f\u0670\u0640]", "", value)
    value = value.replace("\u200c", " ").replace("\u200d", " ")
    return re.sub(r"\s+", " ", value).strip()


def normalize_formula_for_search(formula: str) -> str:
    """Conservative formula search form; never an equivalence key."""
    value = normalize_search_text(formula)
    # Only spelling/whitespace variants are collapsed.  Operators, order,
    # grouping, powers, and operands remain visible and distinct.
    value = re.sub(r"\\\s+", lambda _: "\\", value)
    return re.sub(r"\s*([=^_+\-/*])\s*", r"\1", value)


def bilingual_terms(value: str) -> list[str]:
    normalized = normalize_search_text(value)
    terms = set(re.findall(r"\\[a-z]+|[^\W_]+|[=^_+\-/*]", normalized))
    # Keep common multiplication notation searchable against extracted
    # ``xy``/``x y`` formula text without rewriting the source formula.
    if re.search(r"\bx\s*[＊*×]\s*y\b", normalized):
        terms.add("xy")
    for persian, english in PERSIAN_ENGLISH_TERMS.items():
        if normalize_search_text(persian) in normalized:
            terms.add(english)
            if not english.endswith("s"):
                terms.add(english + "s")
    return sorted(terms)


def _sentences(value: str) -> list[str]:
    return [part.strip() for part in re.split(r"(?<=[.!؟?])\s+", value or "") if part.strip()]


def build_formula_metadata(formula: str, *, context_before: str = "", context_after: str = "",
                           section_path=None) -> dict:
    """Build deterministic generated fields while preserving source formula exactly."""
    exact = formula if isinstance(formula, str) else ""
    normalized = normalize_formula_for_search(exact)
    variables = sorted(set(re.findall(r"(?<![A-Za-z])(?:[A-Za-z][A-Za-z0-9_]*|[α-ωΑ-Ω])", exact)))
    context = " ".join(part for part in (context_before, context_after) if part)
    context_terms = bilingual_terms(context)
    unit_terms = sorted(set(re.findall(
        r"\b(?:kg|g|m|s|sec|min|hour|hours|%|percent|dollar|dollars|unit|units|میلیون|درصد|واحد)\b",
        normalize_search_text(context), re.IGNORECASE)))
    assumption_terms = [sentence for sentence in _sentences(context)
                        if re.search(r"assum|فرض|provided|given|if |when |under |با فرض", sentence, re.IGNORECASE)]
    section = [str(item) for item in (section_path or []) if str(item).strip()]
    description = (_sentences(context)[0] if _sentences(context) else
                   (section[-1] if section else "Formula retrieved by exact-preserving deterministic metadata."))
    aliases = sorted(set([term for term in context_terms if term not in variables] + section))
    return {
        "formula_exact": exact,
        "formula_search": normalized,
        "formula_fingerprint": sha256(exact.encode("utf-8")).hexdigest(),
        "variables": variables,
        "units": unit_terms,
        "assumptions": assumption_terms,
        "section_terms": section,
        "aliases": aliases,
        "description": description,
        "generated_aliases": aliases,
        "generated_description": description,
        "generated": True,
        "generator": "deterministic_formula_metadata_v23",
        "source_fields": ["formula", "context_before", "context_after", "section_path"],
    }
