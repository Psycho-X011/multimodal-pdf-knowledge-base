"""PDF-grounded reconciliation shared by the extraction adapters."""

from __future__ import annotations

import hashlib
import re
from copy import deepcopy
from pathlib import Path
from typing import Any


def _compact(value: Any) -> str:
    return re.sub(r"\s+", " ", str(value or "")).strip().casefold()


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for part in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(part)
    return digest.hexdigest()


def reconcile_with_pdf(document: dict[str, Any], pdf_path: str | Path) -> dict[str, Any]:
    """Annotate blocks with evidence from the original PDF.

    Text is checked by page; visual blocks are retained as explicit evidence
    because a PDF text layer cannot validate image-only equations or figures.
    Missing optional PyMuPDF is reported rather than silently treated as a
    successful validation.
    """

    path = Path(pdf_path).resolve()
    if not path.is_file():
        return {"status": "unavailable", "reason": "pdf_not_found"}
    try:
        import fitz
    except ImportError:
        return {"status": "unavailable", "reason": "pymupdf_not_installed"}

    pdf = fitz.open(str(path))
    try:
        page_text = {number: _compact(pdf[number - 1].get_text("text"))
                     for number in range(1, pdf.page_count + 1)}
        source_hash = _sha256(path)
        for item in document.get("blocks", []):
            page = int(item.get("page", 1))
            content = _compact(item.get("content"))
            if item.get("type") in {"image", "diagram"} or not content:
                item["pdf_validation"] = "visual_only"
            elif page not in page_text:
                item["pdf_validation"] = "page_out_of_range"
            elif content in page_text[page] or _compact(item.get("orig")) in page_text[page]:
                item["pdf_validation"] = "text_present"
            else:
                item["pdf_validation"] = "not_in_text_layer"
            item["source_pdf"] = path.name
            item["source_pdf_sha256"] = source_hash
        document.setdefault("metadata", {}).update({
            "source_pdf_sha256": source_hash,
            "pdf_page_count": pdf.page_count,
            "pdf_reconciliation": "text-layer-and-visual-evidence",
        })
        return {"status": "validated", "page_count": pdf.page_count,
                "text_validated": sum(i.get("pdf_validation") == "text_present"
                                       for i in document.get("blocks", []))}
    finally:
        pdf.close()


def block_fingerprint(item: dict[str, Any]) -> tuple[str, int, str]:
    return (str(item.get("type", "unknown")), int(item.get("page", 1)),
            _compact(item.get("content")))


def clone_block(item: dict[str, Any]) -> dict[str, Any]:
    return deepcopy(item)
