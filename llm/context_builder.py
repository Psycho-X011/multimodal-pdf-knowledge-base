"""Bounded, verbatim evidence contexts with stable provenance identifiers."""

import hashlib
import json


class ContextBuilder:
    def __init__(self, max_context_chars=15000):
        self.max_context_chars = max_context_chars

    @staticmethod
    def evidence_id(chunk):
        identity = json.dumps([chunk.get("chunk_id"), chunk.get("metadata") or {}, chunk.get("content", "")], sort_keys=True, ensure_ascii=False)
        return "E-" + hashlib.sha256(identity.encode("utf-8")).hexdigest()[:16]

    @classmethod
    def citation(cls, chunk):
        metadata = chunk.get("metadata") or {}
        return cls.build_citation(metadata.get("document"), metadata.get("page_start"), metadata.get("page_end"))

    def render(self, chunk):
        metadata = chunk.get("metadata") or {}
        section = metadata.get("section_path", [])
        section = " > ".join(map(str, section)) if isinstance(section, list) else str(section)
        return (
            f"[{self.evidence_id(chunk)}]\n"
            f"Citation: {self.citation(chunk) or 'No verified document citation'}\n"
            f"Document source file: {metadata.get('source') or 'Unavailable'}\n"
            f"Section: {section}\nContent type: {chunk.get('content_type', 'text')}\n"
            f"Content:\n{chunk.get('content', '')}\n"
        )

    def select(self, chunks):
        selected = []
        length = 0
        for chunk in chunks or []:
            if not chunk.get("content", "").strip():
                continue
            size = len(self.render(chunk)) + (2 if selected else 0)
            if length + size > self.max_context_chars:
                continue  # Never truncate formulas; smaller later evidence can still fit.
            selected.append(chunk)
            length += size
        return selected

    def build(self, retrieved_chunks):
        return "\n\n".join(self.render(c) for c in self.select(retrieved_chunks)) or "No relevant information was found in the document."

    @staticmethod
    def build_citation(document, page_start, page_end):
        if not document or page_start is None:
            return None
        if page_end is None or page_end == page_start:
            return f"{document}, p. {page_start}"
        return f"{document}, pp. {page_start}-{page_end}"
