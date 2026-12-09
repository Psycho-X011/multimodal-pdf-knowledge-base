"""Validated learning-to-rank dataset and training helpers."""
from __future__ import annotations

from collections.abc import Iterable, Mapping

from machine_learning.supervised import ranking_metrics, train_task, validate_rows


def _feedback_rows(feedback: Iterable[Mapping]) -> list[dict]:
    result = []
    for item in feedback:
        query = str(item.get("query", "")).strip()
        chunks = item.get("chunk_ids", [])
        category = item.get("category")
        if not query or not isinstance(chunks, (list, tuple)):
            continue
        if category == "incorrect_retrieval":
            grade = 0
        elif category == "correct_answer":
            grade = 3
        else:
            continue
        feedback_id = item.get("created_at") or item.get("model_version") or query
        query_id = f"feedback:{feedback_id}:{query}"
        for chunk_id in chunks:
            if not isinstance(chunk_id, str) or not chunk_id.strip():
                continue
            result.append({
                "task": "relevance", "query_id": query_id,
                "candidate_id": chunk_id, "document_id": item.get("correct_document") or chunk_id,
                "query": query, "context": chunk_id, "label": grade,
                "label_source": "human_feedback",
            })
    return result


class RelevanceDatasetBuilder:
    """Build and validate query-grouped relevance rows from labels and feedback."""

    def build(self, labels: Iterable[Mapping] = (), feedback: Iterable[Mapping] = ()) -> list[dict]:
        if hasattr(feedback, "export_relevance_feedback"):
            feedback = feedback.export_relevance_feedback()
        rows = [dict(row) for row in labels] + _feedback_rows(feedback)
        validated = validate_rows(rows)
        if not validated:
            raise ValueError("No validated relevance labels or usable feedback were supplied.")
        if any(row["task"] != "relevance" for row in validated):
            raise ValueError("The LTR dataset accepts relevance rows only.")
        return validated

    __call__ = build


def build_relevance_dataset(labels=(), feedback=()):
    return RelevanceDatasetBuilder().build(labels, feedback)


def train_ltr(rows, test_size=0.25, seed=42):
    return train_task(rows, "relevance", test_size=test_size, seed=seed)


def evaluate_ltr(model, rows):
    validated = validate_rows(rows)
    if any(row["task"] != "relevance" for row in validated):
        raise ValueError("LTR evaluation accepts relevance rows only.")
    return ranking_metrics(model, validated)


__all__ = ["RelevanceDatasetBuilder", "build_relevance_dataset", "train_ltr", "evaluate_ltr"]
