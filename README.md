# Multimodal PDF Knowledge Base

A local PDF processing, semantic search, and Retrieval-Augmented Generation (RAG) system with Model Context Protocol (MCP) integration.

The system automatically discovers PDF documents, extracts and analyzes their content, generates semantic embeddings, stores them in a persistent Qdrant vector database, and provides document search and question-answering capabilities through an MCP-enabled AI agent.

## Features

- Automatic PDF discovery and processing.
- PDF parsing using MinerU.
- Text, table, image, and chart extraction.
- Structured content analysis using Ollama.
- Content-based document chunking.
- Semantic embeddings using BGE-M3.
- Local persistent vector storage using Qdrant.
- Semantic document retrieval.
- Retrieval-Augmented Generation (RAG).
- MCP server with document-related tools.
- MCP client and tool-calling AI agent.
- Configurable LLM providers for MCP question answering.
- Incremental processing to avoid unnecessary reprocessing.
- Processing manifests, error reports, and pipeline statistics.

## Architecture

### 1. PDF Processing Pipeline

```text
PDF Documents
     |
     v
data/raw/
     |
     v
PDF Scanner
     |
     v
MinerU PDF Processor
     |
     v
Content Extraction
     |
     +------ Text
     +------ Tables
     +------ Images
     +------ Charts
     |
     v
Content Analysis (Ollama)
     |
     v
Structured Content
     |
     v
Content-Based Chunking
     |
     v
BGE-M3 Embeddings
     |
     v
Qdrant Vector Database
```

### 2. MCP and Question Answering

```text
User Question
     |
     v
MCP AI Agent
     |
     v
MCP LLM Provider
     |
     v
Tool Selection
     |
     v
MCP Client
     |
     v
MCP Server
     |
     +------ list_documents
     +------ get_document_info
     +------ search_documents
     +------ ask_pdf
     |
     v
RAG Pipeline
     |
     v
Qdrant Retrieval
     |
     v
Context Building
     |
     v
MCP Answer Generation
     |
     v
Final Answer with Sources
```

## Requirements

- Python 3.13
- Ollama
- Compatible Ollama models
- Hugging Face account/token when required for model access
- Sufficient disk space for PDF processing, models, and vector storage

## Installation

### 1. Create a Virtual Environment

```bash
python3 -m venv .venv
```

Activate it:

```bash
source .venv/bin/activate
```

### 2. Install Dependencies

```bash
python -m pip install --upgrade pip
pip install -r requirements.txt
```

### 3. Configure Environment Variables

Create your local configuration:

```bash
cp .env.example .env
```

Edit `.env` and configure the required values.

Never commit `.env` or expose API keys.

### 4. Configure Ollama

Install Ollama and make sure it is running.

For PDF analysis, download the configured vision-language model:

```bash
ollama pull qwen2.5vl:7b
```

For MCP question answering, download the configured model. For example:

```bash
ollama pull qwen3:8b
```

Verify installed models:

```bash
ollama list
```

### 5. Add PDF Documents

Place PDF files inside:

```text
data/raw/
```

The pipeline automatically discovers PDF files in this directory.

## Environment Configuration

PDF analysis and MCP question answering use separate LLM configurations.

### PDF Analysis

```env
ANALYSIS_LLM_PROVIDER=ollama
ANALYSIS_OLLAMA_MODEL=qwen2.5vl:7b
ANALYSIS_OLLAMA_HOST=http://localhost:11434
```

Ollama is used during PDF processing and content analysis.

### MCP Question Answering

```env
MCP_LLM_PROVIDER=ollama
MCP_OLLAMA_MODEL=qwen3:8b
MCP_OLLAMA_HOST=http://localhost:11434
```

The MCP agent and RAG question-answering layer use the configured MCP provider.

### Company LLM Configuration

```env
COMPANY_LLM_BASE_URL=
COMPANY_LLM_MODEL=
COMPANY_LLM_API_KEY=
```

Company LLM integration is reserved for MCP question answering.

A compatible provider implementation and the company's API specifications are required before enabling this option.

When the company provider is implemented, the intended configuration is:

```env
MCP_LLM_PROVIDER=company
```

PDF analysis remains independently configured to use Ollama.

**Important:** Filling in the company environment variables alone does not implement or activate the company integration.

## Usage

### 1. Process PDF Documents

Run:

```bash
python main.py
```

The pipeline will:

1. Scan `data/raw/`.
2. Discover PDF documents.
3. Extract document content using MinerU.
4. Analyze extracted content.
5. Generate structured chunks.
6. Generate BGE-M3 embeddings.
7. Store vectors in Qdrant.
8. Generate processing statistics and error reports.

Unchanged documents can be skipped using processing manifests and configuration checks.

### 2. Start the Interactive AI Agent

Run:

```bash
python ask_pdf.py
```

The agent connects to the MCP server and uses its available tools to answer questions about indexed PDF documents.

Type:

```text
exit
```

to stop the application.

### 3. Start the MCP Server Independently

Run from the project root:

```bash
python -m mcp_server.server
```

The server uses STDIO transport and is designed to be launched by an MCP-compatible client.

## MCP Tools

| Tool | Description |
|---|---|
| `ask_pdf` | Answer questions using retrieved PDF content. |
| `search_documents` | Search indexed document chunks using semantic similarity. |
| `list_documents` | List documents indexed in Qdrant. |
| `get_document_info` | Retrieve local document information and chunk statistics. |

Note: `list_documents` reads indexed document names from Qdrant. `get_document_info` requires the corresponding processed document data to be available locally.

## Project Structure

```text
LLM PROJECT/
│
├── data/
│   ├── raw/
│   ├── processed/
│   └── vector_db/
│
├── extraction/
│
├── intelligence/
│   ├── embedding_manager.py
│   ├── table_analyzer.py
│   ├── chart_analyzer.py
│   └── image_analyzer.py
│
├── llm/
│   ├── rag_pipeline.py
│   ├── llm_factory.py
│   ├── ollama_provider.py
│   ├── context_builder.py
│   └── prompt_builder.py
│
├── mcp_server/
│   ├── server.py
│   ├── client.py
│   └── agent.py
│
├── preprocessing/
│   ├── pdf_processor.py
│   └── pdf_scanner.py
│
├── processing/
│   └── chunker.py
│
├── vector_store/
│   └── qdrant_manager.py
│
├── tests/
│
├── .env.example
├── .gitignore
├── ask_pdf.py
├── main.py
├── requirements.txt
└── README.md
```

## Storage

| Data | Location |
|---|---|
| Original PDF files | `data/raw/` |
| Processed documents | `data/processed/pdf/` |
| Qdrant database | `data/vector_db/` |
| Processing error report | `data/processed/pipeline_errors.json` |

Qdrant uses local persistent storage. A separate Qdrant server is not required for the current configuration.

## Testing

Run the MCP client integration tests:

```bash
python tests/test_mcp_client.py
```

Check Python syntax:

```bash
python -m compileall -q main.py ask_pdf.py extraction intelligence llm mcp_server preprocessing processing vector_store tests
```

Check dependency consistency:

```bash
python -m pip check
```

## Important Notes

- PDF analysis and MCP question answering have independent LLM configurations.
- Ollama is used for PDF analysis.
- BGE-M3 embeddings are independent of the answer-generation LLM.
- Changing the MCP answer-generation provider does not require regenerating embeddings.
- The current vector database uses local persistent storage.
- The Company LLM provider requires implementation based on the company's API specifications.
- Do not commit API keys, confidential documents, local databases, or private environment files.