"""Deterministic validation and manifest helpers for safe incremental indexing."""

from __future__ import annotations

import hashlib
import json
from collections import Counter
from pathlib import Path
from typing import Any


INDEX_SCHEMA_VERSION = "3"


def canonical_digest(value: Any) -> str:
    """Return a stable SHA-256 digest for JSON-compatible data."""

    encoded = json.dumps(
        value,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def build_pipeline_config(
    *,
    chunker_version: str,
    chunk_size: int,
    chunk_overlap: int,
    embedding_model: str,
    embedding_dimension: int,
    extraction_mode: str = "mineru",
    extraction_options: dict[str, Any] | None = None,
    reconciliation_policy: str = "pdf-evidence-preserve-uncertain-v1",
) -> dict[str, Any]:
    """Build the complete configuration identity used by cache checks."""

    return {
        "schema_version": INDEX_SCHEMA_VERSION,
        "chunker": {
            "version": chunker_version,
            "chunk_size": chunk_size,
            "chunk_overlap": chunk_overlap,
        },
        "embedding": {
            "model": embedding_model,
            "dimension": embedding_dimension,
        },
        "extraction": {
            "mode": extraction_mode,
            "options": extraction_options or {},
            "reconciliation_policy": reconciliation_policy,
        },
    }


def build_pipeline_manifest(
    *,
    document: str,
    source_file: str,
    source_sha256: str,
    config: dict[str, Any],
    embedded_chunks: list[dict[str, Any]],
    indexed: bool,
    indexed_at: str,
) -> dict[str, Any]:
    """Create a manifest that detects stale artifacts without storing vectors."""

    chunk_ids = [chunk.get("chunk_id") for chunk in embedded_chunks]
    content_types = Counter(
        chunk.get("content_type", "unknown") for chunk in embedded_chunks
    )
    formula_ids = [
        chunk.get("chunk_id")
        for chunk in embedded_chunks
        if chunk.get("content_type") == "formula"
    ]

    return {
        "manifest_version": INDEX_SCHEMA_VERSION,
        "document": document,
        "source_file": source_file,
        "source_sha256": source_sha256,
        "config": config,
        "config_digest": canonical_digest(config),
        "embedding_model": config["embedding"]["model"],
        "embedding_dimension": config["embedding"]["dimension"],
        "chunk_count": len(embedded_chunks),
        "chunk_ids": chunk_ids,
        "chunk_ids_digest": canonical_digest(chunk_ids),
        "content_type_counts": dict(sorted(content_types.items())),
        "formula_chunk_ids": formula_ids,
        "indexed": indexed,
        "indexed_at": indexed_at,
    }


def validate_artifacts(
    chunks: list[dict[str, Any]],
    embedded_chunks: list[dict[str, Any]],
    *,
    expected_dimension: int,
) -> dict[str, Any]:
    """Validate chunk/embedding parity before any vector-store write."""

    chunk_ids = [chunk.get("chunk_id") for chunk in chunks]
    embedded_ids = [chunk.get("chunk_id") for chunk in embedded_chunks]

    if not all(chunk_ids) or len(set(chunk_ids)) != len(chunk_ids):
        raise ValueError("Chunks contain missing or duplicate chunk IDs.")
    if not all(embedded_ids) or len(set(embedded_ids)) != len(embedded_ids):
        raise ValueError("Embedded chunks contain missing or duplicate chunk IDs.")
    if chunk_ids != embedded_ids:
        raise ValueError("Chunk and embedding order/identity mismatch.")

    for chunk in embedded_chunks:
        vector = chunk.get("embedding")
        if not isinstance(vector, list) or len(vector) != expected_dimension:
            raise ValueError(
                f"Invalid embedding dimension for {chunk.get('chunk_id')}."
            )

    return {
        "chunk_count": len(chunks),
        "embedding_count": len(embedded_chunks),
        "formula_count": sum(
            chunk.get("content_type") == "formula" for chunk in chunks
        ),
        "chunk_ids_digest": canonical_digest(chunk_ids),
    }


def load_json(path: Path) -> dict[str, Any]:
    """Load a JSON object used by an index artifact."""

    with path.open("r", encoding="utf-8") as file:
        value = json.load(file)
    if not isinstance(value, dict):
        raise ValueError(f"Expected a JSON object: {path}")
    return value
