# Multimodal PDF Knowledge Base

A local PDF processing and Retrieval-Augmented Generation (RAG) system with MCP integration.

The system automatically processes PDF documents, extracts structured content, generates semantic embeddings, stores them in a local Qdrant database, and provides document search and question-answering capabilities.

## Features

- Automatic PDF discovery and processing.
- PDF parsing using MinerU.
- Text, table, image, and chart extraction.
- Structured content analysis using Ollama.
- Content-based document chunking.
- Semantic embeddings using BGE-M3.
- Local vector storage using Qdrant.
- Semantic document search.
- Retrieval-Augmented Generation (RAG).
- MCP server integration.
- Configurable LLM providers for MCP question answering.
- Incremental processing to avoid unnecessary reprocessing.
- Processing error reports and pipeline statistics.

## Architecture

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
Content Analysis
     |
     v
Structured JSON
     |
     v
Content-Based Chunking
     |
     v
BGE-M3 Embeddings
     |
     v
Qdrant Vector Database
     |
     v
Retriever
     |
     v
Context Builder
     |
     v
LLM Provider
     |
     v
Answer
```

## Requirements

- Python 3.13
- Ollama
- A compatible local Ollama model
- Hugging Face account/token if required by model downloads

## Installation

### 1. Clone or copy the project

Open a terminal in the project directory.

### 2. Create a virtual environment

```bash
python3 -m venv .venv
```

Activate it:

```bash
source .venv/bin/activate
```

### 3. Install dependencies

```bash
pip install --upgrade pip
pip install -r requirements.txt
```

### 4. Configure environment variables

Copy the example configuration:

```bash
cp .env.example .env
```

Edit `.env` and configure the required values.

### 5. Configure Ollama

Install and start Ollama.

Download the configured model:

```bash
ollama pull qwen2.5vl:7b
```

Make sure Ollama is running and the model is available:

```bash
ollama list
```

### 6. Add PDF documents

Place PDF files inside:

```text
data/raw/
```

The pipeline automatically discovers PDF files in this directory.

## Environment Configuration

The project separates PDF analysis configuration from MCP question-answering configuration.

### PDF Analysis

```env
ANALYSIS_LLM_PROVIDER=ollama
ANALYSIS_OLLAMA_MODEL=qwen2.5vl:7b
ANALYSIS_OLLAMA_HOST=http://localhost:11434
```

Ollama is used during document analysis and processing.

### MCP Server

```env
MCP_LLM_PROVIDER=ollama
MCP_OLLAMA_MODEL=qwen2.5vl:7b
MCP_OLLAMA_HOST=http://localhost:11434
```

The MCP server uses its independently configured LLM provider.

### Company LLM

```env
COMPANY_LLM_BASE_URL=
COMPANY_LLM_MODEL=
COMPANY_LLM_API_KEY=
```

Company LLM integration is reserved for the MCP question-answering layer. A compatible provider implementation and the company's API specifications are required before this option can be enabled.

**Never commit `.env` or expose API keys.**

## Usage

### 1. Process PDF Documents

Run:

```bash
python main.py
```

The pipeline will:

1. Scan `data/raw/`.
2. Process discovered PDF documents.
3. Extract and analyze document content.
4. Generate structured chunks.
5. Create embeddings.
6. Store vectors in Qdrant.
7. Generate processing statistics and error reports.

### 2. Ask Questions from the Terminal

Run:

```bash
python ask_pdf.py
```

Enter a question and receive an answer with its retrieved sources.

Type:

```text
exit
```

to stop the application.

### 3. Start the MCP Server

Run from the project root:

```bash
python -m mcp_server.server
```

The server uses the STDIO transport and is intended to be launched by an MCP-compatible client.

## MCP Tools

The MCP server exposes the following tools:

| Tool | Description |
|---|---|
| `ask_pdf` | Ask questions about indexed PDF documents. |
| `search_documents` | Search document chunks using semantic similarity. |
| `list_documents` | List available processed documents. |
| `get_document_info` | Retrieve document metadata and chunk statistics. |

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
│   └── chart_analyzer.py
│
├── llm/
│   ├── rag_pipeline.py
│   ├── llm_factory.py
│   ├── ollama_provider.py
│   ├── context_builder.py
│   └── prompt_builder.py
│
├── mcp_server/
│   └── server.py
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

- Original PDF files: `data/raw/`
- Processed documents: `data/processed/`
- Vector database: `data/vector_db/`
- Pipeline error report: `data/processed/pipeline_errors.json`

The vector database uses local persistent storage. A separate Qdrant server is not required for the current configuration.

## Notes

- PDF processing and MCP question answering have separate LLM configurations.
- BGE-M3 embeddings are independent of the answer-generation LLM.
- Changing the MCP answer-generation provider does not require regenerating embeddings.
- Existing processed documents can be skipped when their source files and processing configuration have not changed.
- The Company LLM provider still requires implementation based on the company's API specifications.
- Do not place confidential company documents in public repositories.