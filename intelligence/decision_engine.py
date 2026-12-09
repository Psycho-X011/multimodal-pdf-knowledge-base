"""Local deterministic routing decisions with an auditable reason."""

from __future__ import annotations

import re


class DecisionEngine:
    PROFILES = {"fast", "balanced", "high_accuracy"}

    def decide(self, query, profile="balanced", manual_overrides=None):
        profile = profile if profile in self.PROFILES else "balanced"
        overrides = manual_overrides or {}
        formula = bool(re.search(r"formula|equation|فرمول|معادله|[=^_]", query.casefold()))
        table = bool(re.search(r"table|جدول", query.casefold()))
        decision = {
            "profile": profile,
            "extractor": "mineru",
            "retrieval": "hybrid" if profile != "fast" else "semantic",
            "reranking": profile == "high_accuracy",
            "evidence_validation": True,
            "max_retrieval_attempts": 1 if profile == "fast" else 2,
            "max_answer_corrections": 2 if profile == "high_accuracy" else 1,
            "candidate_pool": {"fast": 10, "balanced": 30, "high_accuracy": 60}[profile],
            "reason": [],
        }
        if formula:
            decision["retrieval"] = "hybrid_formula_aware"
            decision["reason"].append("formula_query")
        if table:
            decision["extractor"] = "hybrid"
            decision["reason"].append("table_query")
        decision.update({key: value for key, value in overrides.items() if key in decision})
        return decision
