#!/usr/bin/env bash
set -euo pipefail

PROJECT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$PROJECT_DIR"

PYTHON_BIN="${PYTHON_BIN:-$PROJECT_DIR/.venv/bin/python}"
if [[ ! -x "$PYTHON_BIN" ]]; then
  echo "Python environment not found: $PYTHON_BIN" >&2
  echo "Set PYTHON_BIN to a compatible virtual-environment interpreter." >&2
  exit 1
fi

export RAG_VECTOR_DB_PATH="${RAG_VECTOR_DB_PATH:-$PROJECT_DIR/data/vector_db}"
export RAG_COLLECTION_NAME="${RAG_COLLECTION_NAME:-pdf_knowledge_base_staging}"
export RAG_PROCESSED_DIR="${RAG_PROCESSED_DIR:-$PROJECT_DIR/data/processed/pdf}"
export RAG_UI_DATA_DIR="${RAG_UI_DATA_DIR:-$PROJECT_DIR/data/ui}"
export RAG_UI_COLLECTION="${RAG_UI_COLLECTION:-pdf_knowledge_base_staging}"
export MCP_LLM_PROVIDER="${MCP_LLM_PROVIDER:-ollama}"
export MCP_OLLAMA_MODEL="${MCP_OLLAMA_MODEL:-qwen3:8b}"
export MCP_OLLAMA_HOST="${MCP_OLLAMA_HOST:-http://127.0.0.1:11434}"
export GRADIO_ANALYTICS_ENABLED="${GRADIO_ANALYTICS_ENABLED:-False}"

exec "$PYTHON_BIN" -m ui.app
