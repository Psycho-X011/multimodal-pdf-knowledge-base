# Changelog

## v1.0.0-beta — 2026-12-09

### Added

- PDF-first grounded RAG with mandatory retrieval for document questions.
- Formula-aware chunking, metadata, Persian/English terminology mapping and citation records.
- MinerU and Docling extraction adapters with selectable extraction modes.
- Local Qdrant staging/production migration workflow with integrity manifests.
- Gradio chatbot, Dashboard, persistent chat history, rename, delete and confirmed clear-all operations.
- Optional local BGE reranker path and separate analysis/QA model configuration.
- Regression, extraction, retrieval, lifecycle and UI test coverage.

### Verified

- Production migration from the verified MinerU-only formula-aware staging candidate.
- Production Qdrant backup and SQLite integrity check.
- MCP tools, local Ollama answer generation, UI and Dashboard smoke tests.
- Full local test suite: 153 tests passed.

### Known limitations

- Retrieval accuracy remains below the provisional acceptance targets.
- Exact mathematical OCR is not production-safe for all image-only formulas.
- Qwen3-VL is not installed; `qwen3:8b` is text-only.
- Learning-to-Rank remains experimental because validated labels are insufficient.
- ResourceWarning messages from SQLite/event-loop paths remain in the full suite.
- The pre-existing tracked private Qdrant backup was removed from the published history in the isolated release clone; the original local repository and all production data remain preserved outside the published tree.
