"""Evidence availability heuristics, not semantic sufficiency guarantees."""

import math
import re

from llm.context_builder import ContextBuilder
from llm.answer_validator import AnswerValidator
from processing.formula_metadata import bilingual_terms


class EvidenceGate:
    _STOPWORDS = {
        "what", "which", "where", "when", "does", "the", "is", "for",
        "this", "that", "from", "with", "formula", "equation", "show",
        "فرمول", "معادله", "چیست", "برای", "این", "آن", "را", "در",
    }
    @staticmethod
    def score(chunk):
        try:
            score = float(chunk.get("semantic_score", chunk.get("score", 0)))
            return score if math.isfinite(score) else 0.0
        except (TypeError, ValueError):
            return 0.0

    def assess(self, question, chunks):
        content = [c for c in chunks or [] if c.get("content", "").strip()]
        cited = [c for c in content if ContextBuilder.citation(c)]
        formula_required = bool(re.search(r"formula|equation|فرمول|معادله|[=^_]", question.casefold()))
        formulas = [c for c in cited if AnswerValidator.formulas([c])]
        formula_available = bool(formulas)
        query_terms = {
            term.casefold() for term in re.findall(r"[\w]+", question, re.UNICODE)
            if term.casefold() not in self._STOPWORDS and len(term) > 1
        }
        # A formula in the candidate pool is not evidence for an unrelated
        # formula question. Require at least one non-generic query term in
        # the formula chunk, unless the question itself has no specific term.
        relevant_formulas = [
            c for c in formulas
            if not query_terms or any(
                term in bilingual_terms(c.get("content", "") + " " +
                                        " ".join(map(str, (c.get("metadata") or {}).get("section_path", []))))
                for term in bilingual_terms(question)
            )
        ]
        # A request for a document identifier cannot be supported by merely
        # semantically similar prose. Keep this explicit until a calibrated
        # claim retriever exists; it avoids presenting an unrelated passage as
        # evidence for an ISBN/DOI lookup.
        identifier_terms = {"isbn", "doi"}
        if identifier_terms & set(bilingual_terms(question)):
            identifier_supported = any(
                identifier_terms & set(bilingual_terms(c.get("content", "")))
                for c in cited
            )
            if not identifier_supported:
                return {
                    "status": "insufficient",
                    "content_count": len(content),
                    "citation_supported_count": len(cited),
                    "formula_available": formula_available,
                    "formula_relevant": bool(relevant_formulas),
                    "formula_required": formula_required,
                    "semantic_verified": False,
                }
        visual_terms = {"image", "figure", "diagram", "manometer", "u-shaped", "تصویر", "شکل"}
        requested_visual = visual_terms & set(bilingual_terms(question))
        if requested_visual and not any(
            c.get("content_type") in {"image", "chart", "diagram"} for c in cited
        ):
            evidence_terms = set(bilingual_terms(" ".join(c.get("content", "") for c in cited)))
            if not requested_visual & evidence_terms:
                return {
                    "status": "insufficient",
                    "content_count": len(content),
                    "citation_supported_count": len(cited),
                    "formula_available": formula_available,
                    "formula_relevant": bool(relevant_formulas),
                    "formula_required": formula_required,
                    "semantic_verified": False,
                }
        # Missing scores are accepted for standalone availability inspection;
        # retrieval results always carry scores. Fusion scores are not probabilities.
        strong = [c for c in cited if self.score(c) >= 0.45 or "score" not in c]
        sufficient = bool(strong) and (
            not formula_required
            or any(c in strong for c in relevant_formulas)
        )
        return {
            "status": "sufficient" if sufficient else "partial" if cited else "insufficient",
            "content_count": len(content),
            "citation_supported_count": len(cited),
            "formula_available": formula_available,
            "formula_relevant": bool(relevant_formulas),
            "formula_required": formula_required,
            "semantic_verified": False,
        }
