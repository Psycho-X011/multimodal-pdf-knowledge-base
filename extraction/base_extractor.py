"""Shared extraction interface and normalized document contract."""

from __future__ import annotations

from abc import ABC, abstractmethod
from pathlib import Path
from typing import Any


class BaseExtractor(ABC):
    """Extractor interface used by MinerU, Docling, and hybrid routing."""

    name = "unknown"

    @abstractmethod
    def extract(self, pdf_path: str | Path) -> dict[str, Any]:
        """Extract a document into the normalized schema."""


def block(
    *,
    block_type: str,
    content: str = "",
    page: int = 1,
    provenance: str,
    **metadata: Any,
) -> dict[str, Any]:
    """Create a normalized content block with explicit provenance."""

    return {
        "type": block_type,
        "content": content,
        "page": page,
        "provenance": provenance,
        **metadata,
    }
