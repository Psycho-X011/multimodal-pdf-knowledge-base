from pathlib import Path
import atexit
import json
import os
import sys
from contextlib import redirect_stdout

from mcp.server.fastmcp import FastMCP
from llm.rag_pipeline import RAGPipeline


# Project paths
PROJECT_ROOT = Path(__file__).resolve().parents[1]
PROCESSED_DIR = Path(os.getenv(
    "RAG_PROCESSED_DIR", str(PROJECT_ROOT / "data" / "processed" / "pdf")
)).resolve()

# Ensure relative paths work regardless of where MCP is launched
os.chdir(PROJECT_ROOT)


mcp = FastMCP("PDF Knowledge Base")

rag_pipeline = None


def get_rag():

    global rag_pipeline

    if rag_pipeline is None:

        # MCP stdio uses stdout for JSON-RPC messages.
        # Redirect application logs to stderr.
        with redirect_stdout(sys.stderr):
            rag_pipeline = RAGPipeline(
                top_k=5,
                provider_env="MCP_LLM_PROVIDER"
            )

    return rag_pipeline


def close_rag():

    global rag_pipeline

    if rag_pipeline is not None:

        try:
            rag_pipeline.close()

        except Exception as error:
            print(
                f"Error closing RAG resources: {error}",
                file=sys.stderr
            )

        finally:
            rag_pipeline = None


# Close resources when the server exits
atexit.register(close_rag)


@mcp.tool()
def ask_pdf(question: str, answer_mode: str = "pdf_first",
            document: str | None = None, profile: str = "balanced") -> str:
    """
    Ask a question about the indexed PDF documents.
    Answers are generated using retrieved document context.
    """

    try:

        with redirect_stdout(sys.stderr):
            # Preserve the original single-argument tool contract as well.
            options = {}
            if answer_mode != "pdf_first":
                options["answer_mode"] = answer_mode
            if document:
                options["document"] = document
            if profile != "balanced":
                options["profile"] = profile
            result = get_rag().ask(question, **options)

        return json.dumps(
            result,
            ensure_ascii=False,
            indent=2
        )

    except Exception:
        # Provider exceptions may contain credentials, URLs or document text.
        return json.dumps({"error": "Question processing failed; inspect local service configuration.",
                           "answer": "پاسخ‌گویی با خطا متوقف شد؛ نتیجه‌ای تأیید نشده است.",
                           "grounding_status": "error", "sources": []}, ensure_ascii=False)


@mcp.tool()
def search_documents(query: str, limit: int = 5) -> str:
    """
    Search indexed PDF documents using semantic similarity.
    Returns relevant chunks and their source information.
    """

    try:

        with redirect_stdout(sys.stderr):

            rag = get_rag()

            query_embedding = rag.embedding_manager.model.encode(
                query,
                normalize_embeddings=True,
                convert_to_numpy=True
            ).tolist()

            results = rag.qdrant.search(
                query_embedding=query_embedding,
                limit=limit
            )

        return json.dumps(
            results,
            ensure_ascii=False,
            indent=2,
            default=str
        )

    except Exception as error:

        return f"Search error: {error}"


@mcp.tool()
def list_documents() -> str:
    """
    List all PDF documents indexed in Qdrant.
    """

    try:
        rag = get_rag()

        documents = set()
        offset = None

        while True:
            points, offset = rag.qdrant.client.scroll(
                collection_name=rag.qdrant.collection_name,
                limit=100,
                offset=offset,
                with_payload=["metadata"],
                with_vectors=False
            )

            for point in points:
                payload = point.payload or {}
                metadata = payload.get("metadata") or {}

                document_name = metadata.get("document")

                if document_name:
                    documents.add(document_name)

            if offset is None:
                break

        return json.dumps(
            sorted(documents),
            ensure_ascii=False,
            indent=2
        )

    except Exception as error:
        return f"Error listing documents: {error}"

    
@mcp.tool()
def get_document_info(document_name: str) -> str:
    """
    Get metadata and chunk statistics for a processed PDF document.
    """

    requested = Path(document_name)
    if requested.name != document_name or document_name in {"", ".", ".."}:
        return "Invalid document name."

    processed_root = PROCESSED_DIR.resolve()
    candidates = [document_name]
    if requested.suffix.lower() == ".pdf":
        candidates.append(requested.stem)

    document_dir = None
    for candidate in candidates:
        candidate_dir = (PROCESSED_DIR / candidate).resolve()
        if candidate_dir.is_relative_to(processed_root) and candidate_dir.is_dir():
            document_dir = candidate_dir
            break

    if document_dir is None:
        return f"Document not found: {document_name}"

    chunks_file = document_dir / "chunks.json"

    if not chunks_file.is_file():
        return f"Document not found: {document_name}"

    try:

        with chunks_file.open("r", encoding="utf-8") as file:
            data = json.load(file)

        chunks = data.get("chunks", [])

        content_types = {}

        for chunk in chunks:

            content_type = chunk.get(
                "content_type",
                "unknown"
            )

            content_types[content_type] = (
                content_types.get(content_type, 0) + 1
            )

        resolved_document = data.get("document") or document_dir.name
        info = {
            "document": resolved_document,
            "requested_document": document_name,
            "total_chunks": len(chunks),
            "content_types": content_types,
            "metadata": data.get("metadata", {})
        }

        return json.dumps(
            info,
            ensure_ascii=False,
            indent=2,
            default=str
        )

    except Exception as error:

        return f"Error reading document: {error}"


if __name__ == "__main__":

    mcp.run(transport="stdio")
