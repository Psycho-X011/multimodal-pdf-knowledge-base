"""Local supervised routing and pairwise ranking from explicit curated labels.

Rows: task, document_id, query, context, label, label_source (human or synthetic).
Relevance additionally requires query_id and candidate_id and integer grades 0..3.
Synthetic labels are for mechanics only; they never qualify for normal promotion.
"""
import hashlib
import json
import math

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import ndcg_score
from sklearn.model_selection import GroupShuffleSplit
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from machine_learning.evaluator import evaluate_predictions

TASKS = {"query", "formula", "evidence", "extractor", "model", "relevance"}
LABEL_SOURCES = {"human", "human_feedback", "synthetic"}


def validate_row(row):
    if not isinstance(row, dict) or row.get("task") not in TASKS:
        raise ValueError("Unknown training task.")
    for key in ("document_id", "query", "label_source"):
        if not isinstance(row.get(key), str) or not row[key].strip():
            raise ValueError(f"Missing or invalid {key}.")
    if row["label_source"] not in LABEL_SOURCES:
        raise ValueError("Labels must be explicitly human, human_feedback, or synthetic.")
    if not isinstance(row.get("context", ""), str):
        raise ValueError("Context must be text.")
    if row["task"] == "relevance":
        for key in ("query_id", "candidate_id", "context"):
            if not isinstance(row.get(key), str) or not row[key].strip():
                raise ValueError(f"Relevance requires {key}.")
        if type(row.get("label")) is not int or not 0 <= row["label"] <= 3:
            raise ValueError("Relevance grade must be an integer from 0 to 3.")
    elif not isinstance(row.get("label"), str) or not row["label"].strip():
        raise ValueError("Routing requires an explicit nonempty class label.")
    return dict(row)


def validate_rows(rows):
    rows = [validate_row(row) for row in rows]
    seen = set()
    queries = {}
    for row in rows:
        key = (row["task"], row["document_id"], row["query"], row.get("context", ""))
        if row["task"] == "relevance":
            key = (row["task"], row["query_id"], row["candidate_id"])
            previous = queries.setdefault(row["query_id"], row["query"])
            if previous != row["query"]:
                raise ValueError("A query_id must identify one query.")
        if key in seen:
            raise ValueError("Duplicate or conflicting training example.")
        seen.add(key)
    return rows


def document_split(rows, test_size=0.25, seed=42):
    # Keep query-connected documents together as well as all rows of a document.
    parent = {row["document_id"]: row["document_id"] for row in rows}
    def root(doc):
        while parent[doc] != doc:
            doc = parent[doc]
        return doc
    queries = {}
    for row in rows:
        key = row.get("query_id", row["query"])
        doc = row["document_id"]
        if key in queries:
            parent[root(doc)] = root(queries[key])
        queries[key] = doc
    groups = [root(row["document_id"]) for row in rows]
    if len(set(groups)) < 2:
        raise ValueError("At least two independent document groups are required.")
    train, test = next(GroupShuffleSplit(n_splits=1, test_size=test_size,
                                        random_state=seed).split(rows, groups=groups))
    return [rows[i] for i in train], [rows[i] for i in test]


def query_group_split(rows, test_size=0.25, seed=42):
    """Split relevance rows without putting one query in both partitions."""
    if not 0 < test_size < 1:
        raise ValueError("test_size must be between 0 and 1.")
    groups = [row.get("query_id") for row in rows]
    if any(not isinstance(group, str) or not group for group in groups):
        raise ValueError("Query-group splitting requires query_id on every row.")
    if len(set(groups)) < 2:
        raise ValueError("At least two independent query groups are required.")
    train, test = next(GroupShuffleSplit(n_splits=1, test_size=test_size,
                                        random_state=seed).split(rows, groups=groups))
    return [rows[i] for i in train], [rows[i] for i in test]


def text(row):
    return row["query"] + "\n" + row.get("context", "")


def rank_features(query, content):
    import re
    q = set(re.findall(r"\w+", query.casefold()))
    c = set(re.findall(r"\w+", content.casefold()))
    return [len(q & c) / max(len(q), 1), len(q & c) / max(len(c), 1),
            math.log1p(len(content)), float("=" in content),
            float(query.casefold() in content.casefold())]


class SupervisedRouter:
    def __init__(self, task):
        if task not in TASKS - {"relevance"}:
            raise ValueError("Invalid routing task.")
        self.task = task
        self.model = make_pipeline(TfidfVectorizer(analyzer="char", ngram_range=(2, 4)),
                                   LogisticRegression(max_iter=1000, random_state=42))

    def fit(self, rows):
        self.model.fit([text(row) for row in rows], [row["label"] for row in rows])
        return self

    def predict(self, queries, contexts=None):
        queries = list(queries)
        contexts = [""] * len(queries) if contexts is None else list(contexts)
        if len(queries) != len(contexts):
            raise ValueError("Queries and contexts must have equal lengths.")
        return self.model.predict([text({"query": q, "context": c})
                                   for q, c in zip(queries, contexts)]).tolist()


class PairwiseRanker:
    """Learn preference weights from within-query human relevance differences."""
    def __init__(self):
        self.model = make_pipeline(StandardScaler(), LogisticRegression(
            fit_intercept=False, max_iter=1000, random_state=42))

    def fit(self, rows):
        groups = {}
        for row in rows:
            groups.setdefault(row["query_id"], []).append(row)
        features, labels = [], []
        for group in groups.values():
            for i, first in enumerate(group):
                for second in group[i + 1:]:
                    if first["label"] == second["label"]:
                        continue
                    delta = np.array(rank_features(first["query"], first["context"])) - np.array(
                        rank_features(second["query"], second["context"]))
                    label = int(first["label"] > second["label"])
                    features.extend([delta, -delta])
                    labels.extend([label, 1 - label])
        if not labels:
            raise ValueError("Ranking requires unequal labeled candidates within a query.")
        self.model.fit(features, labels)
        self.pair_count = len(labels) // 2
        return self

    def score(self, query, content, content_type="text"):
        return float(self.model.decision_function([rank_features(query, content)])[0])

    def rerank(self, query, candidates, final_k=8):
        if type(final_k) is not int or final_k < 0:
            raise ValueError("final_k must be a nonnegative integer.")
        scored = [dict(row, rerank_score=self.score(query, row.get("content", "")))
                  for row in candidates]
        return sorted(scored, key=lambda row: row["rerank_score"], reverse=True)[:final_k]


def ranking_metrics(model, rows):
    groups = {}
    for row in rows:
        groups.setdefault(row["query_id"], []).append(row)
    ndcg, reciprocal, correct, pairs = [], [], 0, 0
    for group in groups.values():
        if len(group) < 2 or not any(row["label"] > 0 for row in group):
            raise ValueError("Evaluation queries require multiple candidates and a positive grade.")
        grades = [row["label"] for row in group]
        scores = [model.score(row["query"], row["context"]) for row in group]
        ndcg.append(float(ndcg_score([grades], [scores], k=10)))
        order = sorted(range(len(group)), key=lambda i: scores[i], reverse=True)
        reciprocal.append(next(1 / (rank + 1) for rank, i in enumerate(order) if grades[i] > 0))
        for i in range(len(group)):
            for j in range(i):
                if grades[i] != grades[j]:
                    pairs += 1
                    product = (grades[i] - grades[j]) * (scores[i] - scores[j])
                    correct += 1 if product > 0 else 0.5 if product == 0 else 0
    if not pairs:
        raise ValueError("Evaluation requires at least one unequal relevance pair.")
    return {"ndcg_at_10": float(np.mean(ndcg)), "mrr": float(np.mean(reciprocal)),
            "pairwise_accuracy": correct / pairs, "query_count": len(groups),
            "sample_count": len(rows)}


def train_task(rows, task, test_size=0.25, seed=42):
    if task not in TASKS:
        raise ValueError("Unknown training task.")
    rows = [row for row in validate_rows(rows) if row["task"] == task]
    if not rows:
        return None, {"task": task, "status": "experimental_untrained", "sample_count": 0}
    train, test = query_group_split(rows, test_size, seed) if task == "relevance" else document_split(rows, test_size, seed)
    if task == "relevance":
        model = PairwiseRanker().fit(train)
        metrics = ranking_metrics(model, test)
    else:
        if len({row["label"] for row in train}) < 2:
            raise ValueError("Training partition requires at least two classes.")
        if {row["label"] for row in test} - {row["label"] for row in train}:
            raise ValueError("Validation contains classes absent from training.")
        model = SupervisedRouter(task).fit(train)
        metrics = evaluate_predictions([row["label"] for row in test],
                                       model.predict([row["query"] for row in test],
                                                     [row.get("context", "") for row in test]))
    synthetic_only = all(row["label_source"] == "synthetic" for row in rows)
    metadata = {"task": task,
                "status": "synthetic_mechanics_only" if synthetic_only else "evaluated",
                "metrics": metrics,
                "label_sources": sorted({row["label_source"] for row in rows}),
                "synthetic_only": synthetic_only,
                "train_documents": sorted({row["document_id"] for row in train}),
                "validation_documents": sorted({row["document_id"] for row in test}),
                "train_count": len(train), "validation_count": len(test), "seed": seed,
                "dataset_sha256": hashlib.sha256(json.dumps(rows, sort_keys=True).encode()).hexdigest()}
    return model, metadata
