from __future__ import annotations

import sqlite3
from pathlib import Path


class FeedbackStore:
    CATEGORIES = {
        "correct_answer", "incorrect_answer", "missing_formula", "incorrect_citation",
        "incorrect_assumption", "incorrect_retrieval", "unnecessary_general_knowledge",
        "incomplete_answer",
    }

    def __init__(self, path="data/feedback.sqlite3"):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with sqlite3.connect(self.path) as connection:
            connection.execute("""
                CREATE TABLE IF NOT EXISTS feedback (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    query TEXT NOT NULL,
                    chunk_ids TEXT NOT NULL,
                    grounding_status TEXT,
                    model_version TEXT,
                    category TEXT NOT NULL,
                    corrected_answer TEXT,
                    correct_document TEXT,
                    correct_page INTEGER,
                    created_at TEXT DEFAULT CURRENT_TIMESTAMP
                )
            """)

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_value, traceback):
        # Connections are short-lived and owned by each operation.
        return False

    def add(self, query, chunk_ids, category, **kwargs):
        if category not in self.CATEGORIES:
            raise ValueError(f"Unsupported feedback category: {category}")
        import json
        with sqlite3.connect(self.path) as connection:
            connection.execute(
                "INSERT INTO feedback(query, chunk_ids, grounding_status, model_version, category, corrected_answer, correct_document, correct_page) VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
                (query, json.dumps(chunk_ids), kwargs.get("grounding_status"), kwargs.get("model_version"), category, kwargs.get("corrected_answer"), kwargs.get("correct_document"), kwargs.get("correct_page")),
            )

    def export_relevance_rows(self):
        with sqlite3.connect(self.path) as connection:
            rows = connection.execute("SELECT query, chunk_ids, category FROM feedback").fetchall()
        return rows

    def export_relevance_feedback(self):
        """Return feedback dictionaries for conservative dataset construction."""
        import json

        columns = (
            "query", "chunk_ids", "category", "correct_document", "correct_page",
            "grounding_status", "model_version", "created_at",
        )
        with sqlite3.connect(self.path) as connection:
            rows = connection.execute(
                "SELECT query, chunk_ids, category, correct_document, correct_page, "
                "grounding_status, model_version, created_at FROM feedback ORDER BY id"
            ).fetchall()
        return [dict(zip(columns, row)) | {"chunk_ids": json.loads(row[1])} for row in rows]
