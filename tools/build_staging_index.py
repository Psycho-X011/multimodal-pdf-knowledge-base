"""Build a fresh, isolated index; optionally reuse verified staging artifacts."""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import sys
from datetime import datetime, timezone
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from processing.chunker import ContentChunker
from vector_store.index_integrity import (
    build_pipeline_config, build_pipeline_manifest, canonical_digest, validate_artifacts,
)

RAW_ROOT = PROJECT_ROOT / "data/raw"
PROCESSED_ROOT = PROJECT_ROOT / "data/processed/pdf"
STAGING_ROOT = PROJECT_ROOT / "data/staging_v21"
COLLECTION_NAME = "pdf_knowledge_base_staging"


def load_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def save_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding="utf-8")
    temporary.replace(path)


def safe_relative(value):
    if not isinstance(value, str) or not value or "\\" in value:
        raise ValueError(f"Invalid relative path: {value!r}")
    path = Path(value)
    if path.is_absolute() or ".." in path.parts or ":" in value:
        raise ValueError(f"Unsafe relative path: {value!r}")
    return path


def contained(root, relative):
    path = root / safe_relative(relative)
    if not path.resolve().is_relative_to(root.resolve()):
        raise ValueError(f"Path escapes source root: {path}")
    return path


def overlaps(first, second):
    return first.is_relative_to(second) or second.is_relative_to(first)


def fresh_staging_root(path):
    path = Path(path).absolute()
    if ".." in path.parts or path.is_symlink():
        raise ValueError("Staging path must not traverse parents or be a symlink")
    resolved = path.resolve()
    protected = [PROJECT_ROOT / "data/vector_db", PROJECT_ROOT / "data/processed",
                 PROJECT_ROOT / "data/raw", RAW_ROOT, PROCESSED_ROOT]
    if not path.name.startswith("staging_") or any(
        overlaps(resolved, item.resolve()) for item in protected
    ):
        raise ValueError("Use a separate staging_* directory away from production and sources")
    if path.exists():
        raise FileExistsError(f"Staging destination must be fresh: {path}")
    return resolved


def read_source(document):
    if safe_relative(document).name != document or document in {".", ".."}:
        raise ValueError("Document must be a single directory name")
    source_dir = contained(PROCESSED_ROOT, document)
    structured_path = contained(source_dir, "structured_content.json")
    manifest = load_json(contained(source_dir, "processing_manifest.json"))
    raw_name = manifest.get("source_file")
    if safe_relative(raw_name).name != raw_name or Path(raw_name).stem != document:
        raise ValueError("Source filename does not match document")
    raw = contained(RAW_ROOT, raw_name)
    if raw.suffix.lower() != ".pdf" or manifest.get("status") != "completed":
        raise ValueError("Source must be a completed PDF extraction")
    if manifest.get("source_path") and Path(manifest["source_path"]).resolve() != raw.resolve():
        raise ValueError("Manifest source_path does not match raw PDF")
    digest = hashlib.sha256(raw.read_bytes()).hexdigest()
    if manifest.get("sha256") != digest:
        raise ValueError(f"Raw PDF hash mismatch: {document}")
    for output in manifest.get("outputs", []):
        contained(source_dir, output)
    structured = load_json(structured_path)
    if not isinstance(structured, dict) or not isinstance(structured.get("pages"), list) or not structured["pages"]:
        raise ValueError("Structured content must contain nonempty pages")
    seen = set()
    for page in structured["pages"]:
        if not isinstance(page, dict):
            raise ValueError("Invalid page")
        index = page.get("page_idx")
        if type(index) is not int or index < 0 or index in seen or not isinstance(page.get("blocks"), list):
            raise ValueError("Invalid or duplicate page index/blocks")
        seen.add(index)
        for block in page["blocks"]:
            if not isinstance(block, dict) or not isinstance(block.get("type"), str) or not isinstance(block.get("content", ""), str):
                raise ValueError("Invalid structured block")
            for field in ("captions", "footnotes"):
                # MinerU emits plain strings for some blocks and structured
                # {content, bbox, ...} records for chart notes/captions.
                # Validate the container without discarding either form.
                if field in block and not isinstance(block[field], list):
                    raise ValueError(f"Invalid {field}")
                if field in block:
                    for entry in block[field]:
                        if not isinstance(entry, (str, dict)):
                            raise ValueError(f"Invalid {field} entry")
                        if isinstance(entry, dict) and "content" in entry \
                                and not isinstance(entry["content"], str):
                            raise ValueError(f"Invalid {field} content")
            if block.get("image_source"):
                image = contained(source_dir, block["image_source"])
                if not image.is_file():
                    raise ValueError(f"Missing source image: {image}")
    return structured_path, structured, digest, raw_name


def discover_documents():
    documents = sorted(path.stem for path in RAW_ROOT.iterdir() if path.suffix.lower() == ".pdf" and path.is_file())
    if not documents or len(set(documents)) != len(documents):
        raise ValueError("No raw PDFs or ambiguous duplicate PDF stems")
    return documents


def validate_chunks(chunks, embedded, dimension, document):
    validation = validate_artifacts(chunks, embedded, expected_dimension=dimension)
    if not chunks:
        raise ValueError("No indexable chunks")
    for original, item in zip(chunks, embedded):
        if {k: v for k, v in item.items() if k != "embedding"} != original:
            raise ValueError("Embedding payload differs from chunks")
        if item.get("metadata", {}).get("document") != document:
            raise ValueError("Chunk belongs to another document")
        if not all(type(v) in (float, int) and math.isfinite(v) for v in item["embedding"]):
            raise ValueError("Non-finite or nonnumeric vector")
    return validation


def _chunks_from_extraction(extracted, output):
    """Chunk the router's normalized blocks while retaining provenance."""
    chunker = ContentChunker(chunk_size=500, chunk_overlap=0)
    chunker.document_name = extracted.get("document")
    chunker.source = extracted.get("source_file")
    selected = [item for item in extracted.get("blocks", [])
                if item.get("conflict_selected", True)]
    # Keep every uncertain candidate in extraction.json, but represent an
    # unresolved conflict as one searchable primary block.  Indexing all
    # near-duplicate variants gives each OCR spelling an equal rank-fusion
    # vote and causes formula retrieval to compete with itself.  The omitted
    # variants remain auditable in the primary block metadata.
    grouped = {}
    blocks = []
    for item in selected:
        group = item.get("conflict_group")
        if not group or item.get("conflict_resolution") != "uncertain_preserved":
            blocks.append(item)
            continue
        grouped.setdefault(group, []).append(item)
    for group, candidates in grouped.items():
        chosen = sorted(candidates, key=lambda value: (
            0 if value.get("provenance") == "mineru" else 1,
            0 if value.get("pdf_validation") == "text_present" else 1,
            -len(str(value.get("content", ""))),
            int(value.get("block_index", 0)),
        ))[0]
        primary = dict(chosen)
        primary["uncertain"] = True
        primary["conflict_resolution"] = "uncertain_primary_indexed"
        primary["conflict_alternatives"] = [
            {key: value for key, value in candidate.items()
             if key in {"content", "type", "page", "bbox", "provenance",
                        "pdf_validation", "source_ref", "original_label"}}
            for candidate in candidates if candidate is not chosen
        ]
        blocks.append(primary)
    blocks.sort(key=lambda item: (int(item.get("page", 1)),
                                  int(item.get("reading_order", item.get("block_index", 0))),
                                  int(item.get("block_index", 0))))

    def nearby_formula_context(position, *, before):
        """Return nearby same-page text without replacing formula evidence.

        Router output contains equations as independent blocks.  Passing the
        nearest explanatory text to the chunker restores the variable,
        assumption, and calculation vocabulary that the previous MinerU-only
        chunks carried, while keeping the original LaTeX in ``formula``.
        """
        page = int(blocks[position].get("page", 1))
        step = -1 if before else 1
        candidates = []
        cursor = position + step
        while 0 <= cursor < len(blocks) and len(candidates) < 2:
            item = blocks[cursor]
            item_page = int(item.get("page", 1))
            if item_page != page:
                break
            if item.get("type") in {"text", "paragraph_title", "doc_title"}:
                text = str(item.get("content", "")).strip()
                if text:
                    candidates.append(text)
            cursor += step
        if before:
            candidates.reverse()
        return " ".join(candidates)

    for index, item in enumerate(blocks):
        context_before = context_after = ""
        if item.get("type") == "equation":
            context_before = nearby_formula_context(index, before=True)
            context_after = nearby_formula_context(index, before=False)
        chunker.add_structured_block(item, int(item.get("page", 1)),
                                     context_before=context_before,
                                     context_after=context_after,
                                     block_index=index)
    chunker.flush_text()
    for chunk in chunker.chunks:
        metadata = chunk.setdefault("metadata", {})
        pages = set(metadata.get("pages", []))
        provenance = []
        uncertain = False
        alternatives = []
        for item in blocks:
            if int(item.get("page", 1)) in pages:
                for value in item.get("provenance_sources", [item.get("provenance")]):
                    if value and value not in provenance:
                        provenance.append(value)
                uncertain = uncertain or bool(item.get("uncertain"))
                for alternative in item.get("conflict_alternatives", []):
                    if alternative not in alternatives:
                        alternatives.append(alternative)
        metadata["extractor_provenance"] = provenance
        metadata["uncertain_evidence"] = uncertain
        if alternatives:
            metadata["conflict_alternatives"] = alternatives
    extracted.setdefault("metadata", {})["indexed_block_count"] = len(blocks)
    extracted["metadata"]["preserved_uncertain_block_count"] = sum(
        bool(item.get("uncertain")) for item in blocks
    )
    # Use the same deterministic finalization as the file-based chunker.
    identity_occurrences = {}
    for index, chunk in enumerate(chunker.chunks):
        metadata = chunk["metadata"]
        occurrence_key = json.dumps([chunker.document_name, chunk["content"],
                                     metadata.get("page_start"), chunk["content_type"],
                                     metadata.get("extractor_provenance")], sort_keys=True)
        occurrence = identity_occurrences.get(occurrence_key, 0)
        identity_occurrences[occurrence_key] = occurrence + 1
        chunk["chunk_id"] = chunker.generate_chunk_id(index, chunk["content"], metadata, occurrence)
    save_json(output / "chunks.json", {"chunks": chunker.chunks})
    return {"chunks": chunker.chunks}


def build_document(document_name, embedding_manager, *, staging_root, source, cache_root=None,
                   extraction_mode="mineru", extraction_options=None, router_factory=None):
    structured_path, structured, source_hash, raw_name = source
    output = staging_root / "processed" / document_name
    output.mkdir(parents=True)
    config = build_pipeline_config(chunker_version="4-router-provenance-staging-v24",
        chunk_size=500, chunk_overlap=0, embedding_model=embedding_manager.model_name,
        embedding_dimension=embedding_manager.dimension, extraction_mode=extraction_mode,
        extraction_options=extraction_options)
    identity = {"structured_digest": canonical_digest(structured), "config": config,
                "source_sha256": source_hash, "source_provenance": str(structured_path.resolve())}
    cache_key = canonical_digest(identity)
    chunks_data = embedded_data = None
    if cache_root is not None:
        try:
            cached = contained(Path(cache_root), f"processed/{document_name}")
            previous = load_json(contained(cached, "pipeline_manifest.json"))
            candidate_chunks = load_json(contained(cached, "chunks.json"))
            candidate_embedded = load_json(contained(cached, "embedded_chunks.json"))
            if (previous.get("cache_key") == cache_key and previous.get("indexed") is True
                and previous.get("artifacts_digest") == canonical_digest([candidate_chunks, candidate_embedded])):
                validate_chunks(candidate_chunks["chunks"], candidate_embedded["chunks"], embedding_manager.dimension, document_name)
                chunks_data, embedded_data = candidate_chunks, candidate_embedded
        except (OSError, ValueError, KeyError, TypeError):
            pass  # An invalid cache is never evidence that indexing succeeded.
    cache_hit = chunks_data is not None
    if not cache_hit:
        from extraction.extraction_router import ExtractionRouter
        router = (router_factory or ExtractionRouter)(
            processed_root=output / "extraction")
        extracted = router.extract(RAW_ROOT / raw_name, mode=extraction_mode,
                                   docling_options=extraction_options)
        save_json(output / "extraction.json", extracted)
        chunks_data = _chunks_from_extraction(extracted, output)
        for chunk in chunks_data["chunks"]:
            metadata = chunk["metadata"]
            metadata["source"] = str(structured_path.resolve())
            metadata["source_provenance"] = str(structured_path.parent.resolve())
        # _chunks_from_extraction writes an initial audit artifact before the
        # builder adds source provenance.  Persist the enriched chunks before
        # embedding so the in-memory and embedded payloads have identical
        # metadata and parity validation cannot compare two different inputs.
        save_json(output / "chunks.json", chunks_data)
        embedded_data = embedding_manager.process_file(output / "chunks.json", output / "embedded_chunks.json")
    validation = validate_chunks(chunks_data["chunks"], embedded_data["chunks"], embedding_manager.dimension, document_name)
    save_json(output / "chunks.json", chunks_data)
    save_json(output / "embedded_chunks.json", embedded_data)
    manifest = build_pipeline_manifest(document=document_name, source_file=raw_name,
        source_sha256=source_hash, config=config, embedded_chunks=embedded_data["chunks"], indexed=False, indexed_at="")
    manifest.update(identity, cache_key=cache_key, artifacts_digest=canonical_digest([chunks_data, embedded_data]))
    save_json(output / "pipeline_manifest.json", manifest)
    return embedded_data["chunks"], validation, manifest, cache_hit


def run_pipeline(*, staging_root=STAGING_ROOT, documents=None, cache_root=None,
                 embedding_manager=None, qdrant_factory=None, extraction_mode="mineru",
                 extraction_options=None, router_factory=None):
    root = fresh_staging_root(staging_root)
    documents = documents if documents is not None else discover_documents()
    if not documents or len(set(documents)) != len(documents):
        raise ValueError("Expected unique documents")
    sources = {document: read_source(document) for document in documents}
    if embedding_manager is None:
        os.environ["HF_HUB_OFFLINE"] = "1"
        os.environ["TRANSFORMERS_OFFLINE"] = "1"
        from intelligence.embedding_manager import EmbeddingManager
        embedding_manager = EmbeddingManager(model_name="BAAI/bge-m3", batch_size=16)
    if qdrant_factory is None:
        from vector_store.qdrant_manager import QdrantManager
        qdrant_factory = QdrantManager
    root.mkdir(parents=True, exist_ok=False)
    qdrant = qdrant_factory(storage_path=root / "vector_db", collection_name=COLLECTION_NAME,
                            vector_size=embedding_manager.dimension)
    reports = []
    try:
        for document in documents:
            embedded, validation, manifest, cache_hit = build_document(document, embedding_manager,
                staging_root=root, source=sources[document], cache_root=cache_root,
                extraction_mode=extraction_mode, extraction_options=extraction_options,
                router_factory=router_factory)
            qdrant.upsert_chunks(embedded, [chunk["embedding"] for chunk in embedded])
            consistency = qdrant.verify_document_index(document, manifest["chunk_ids"])
            # Read back actual vectors as well as payloads, including every scroll page.
            stored = []
            offset = None
            while True:
                points, offset = qdrant.client.scroll(collection_name=COLLECTION_NAME,
                    scroll_filter=qdrant._document_filter(document), limit=256, offset=offset,
                    with_payload=True, with_vectors=True)
                stored.extend(points)
                if offset is None:
                    break
            actual = {point.payload.get("chunk_id"): point for point in stored}
            if not consistency["consistent"] or len(stored) != len(embedded) or set(actual) != set(manifest["chunk_ids"]):
                raise RuntimeError("Staging Qdrant consistency check failed")
            for chunk in embedded:
                point = actual[chunk["chunk_id"]]
                if point.payload != {k: v for k, v in chunk.items() if k != "embedding"}:
                    raise RuntimeError("Stored payload mismatch")
                if not isinstance(point.vector, list) or len(point.vector) != embedding_manager.dimension or not all(math.isfinite(v) for v in point.vector):
                    raise RuntimeError("Stored vector missing or invalid")
            # Detect changed sources before certifying this document.
            if read_source(document)[1:] != sources[document][1:]:
                raise RuntimeError("Source changed during staging build")
            manifest.update(indexed=True, indexed_at=datetime.now(timezone.utc).isoformat())
            save_json(root / "processed" / document / "pipeline_manifest.json", manifest)
            reports.append({"document": document, "validation": validation, "cache_hit": cache_hit,
                "formula_vectors": sum(point.payload.get("content_type") == "formula" for point in stored),
                "qdrant_count": len(stored), "consistency": consistency})
        report = {"staging_root": str(root), "collection": COLLECTION_NAME,
                  "extraction_mode": extraction_mode, "documents": reports}
        save_json(root / "staging_report.json", report)
        return report
    finally:
        qdrant.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--document", action="append", help="Repeat to select documents; defaults to all raw PDFs")
    parser.add_argument("--staging-root", type=Path, default=STAGING_ROOT)
    parser.add_argument("--cache-root", type=Path, help="Read-only prior staging artifacts")
    parser.add_argument("--extraction-mode", choices=("mineru", "docling", "hybrid", "auto"),
                        default="mineru")
    parser.add_argument("--docling-option", action="append", default=[], metavar="KEY=VALUE")
    args = parser.parse_args()
    options = {}
    for item in args.docling_option:
        if "=" not in item:
            parser.error("--docling-option must be KEY=VALUE")
        key, value = item.split("=", 1)
        options[key] = value
    print(json.dumps(run_pipeline(staging_root=args.staging_root, documents=args.document,
                                 cache_root=args.cache_root,
                                 extraction_mode=args.extraction_mode,
                                 extraction_options=options), ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
