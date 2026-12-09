"""Lossless bridge between adapter blocks and the pipeline's pages schema."""
from __future__ import annotations

from copy import deepcopy
from typing import Any


def _bbox_sort_key(item: dict[str, Any]) -> tuple[float, float, int]:
    """Return a stable top-to-bottom/left-to-right key for a block."""

    bbox = item.get("bbox")
    if isinstance(bbox, dict):
        # Docling uses BOTTOMLEFT coordinates; using ``t`` as a secondary
        # key is still deterministic and the original bbox is never changed.
        x = bbox.get("l", bbox.get("x", 0))
        y = bbox.get("t", bbox.get("y", 0))
    elif isinstance(bbox, (list, tuple)) and len(bbox) >= 2:
        x, y = bbox[0], bbox[1]
    else:
        x, y = 0, 0
    try:
        return (float(y), float(x), int(item.get("block_index", 0)))
    except (TypeError, ValueError):
        return (0.0, 0.0, int(item.get("block_index", 0) or 0))


def normalize_document(*, document: str, source_file: str,
                       blocks: list[dict[str, Any]], extractor: str,
                       metadata: dict[str, Any] | None = None) -> dict[str, Any]:
    normalized = []
    for index, item in enumerate(blocks):
        value = deepcopy(item)
        value.setdefault("type", "unknown")
        value.setdefault("content", "")
        value["page"] = int(value.get("page", 1))
        if value["page"] < 1:
            raise ValueError("Normalized page numbers must be one-based")
        value.setdefault("provenance", extractor)
        value.setdefault("extractor", extractor)
        value["block_index"] = index
        value.setdefault("reading_order", index)
        normalized.append(value)
    result = {
        "schema_version": "1", "document": document, "source_file": source_file,
        "extractor": extractor, "metadata": deepcopy(metadata or {}), "blocks": normalized,
    }
    result["pages"] = to_pages(result)
    return result


def to_pages(document: dict) -> list[dict]:
    """Keep intra-page reading order and all evidence; adapt formula for chunker."""
    pages = {}
    for source in sorted(
        document.get("blocks", []),
        key=lambda item: (int(item.get("page", 1)),
                          int(item.get("reading_order", item.get("block_index", 0))),
                          _bbox_sort_key(item)),
    ):
        item = deepcopy(source)
        page_idx = int(item.get("page", 1)) - 1
        if item.get("type") == "formula":
            item["type"] = "equation"
        if item.get("type") == "table" and item.get("html"):
            item["content"] = item["html"]
        pages.setdefault(page_idx, []).append(item)
    return [{"page_idx": page, "blocks": pages[page]} for page in sorted(pages)]


def to_middle_json(document: dict) -> dict:
    """TableProcessor expects HTML inside a list of content objects."""
    pages = to_pages(document)
    for page in pages:
        for item in page["blocks"]:
            if item.get("type") == "table":
                item["content"] = [{"type": "html", "content": item.get("html") or item["content"]}]
    return {"pages": pages}
