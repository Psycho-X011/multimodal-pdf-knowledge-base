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

## Development Plan V2 additions

The current implementation records phase evidence in
`DEVELOPMENT_PROGRESS.md`. The release candidate uses a separate staging
index and does not replace `data/vector_db`.

Build/indexing is staging-only. The best verified release configuration is the
MinerU-only formula-aware index at `data/staging_v23_index`; the Hybrid
pipeline remains available for documents where its extraction benchmark is
better.

```bash
python tools/build_staging_index.py \
  --document 'Key_Business_Analytics_The_60+_Tools_Every_Manager_Needs_to_Turn' \
  --staging-root data/staging_v24/staging_release_candidate \
  --extraction-mode mineru
```

## راهنمای استفاده از رابط کاربری

### ۱. اجرای Ollama

برنامه Ollama را در macOS باز کنید. اگر از برنامه دسکتاپ استفاده نمی‌کنید، در یک Terminal اجرا کنید و آن را باز نگه دارید:

```bash
ollama serve
```

اگر پیام اشغال بودن پورت 11434 ظاهر شد، ممکن است Ollama از قبل اجرا باشد. در Terminal دیگری مدل‌های محلی را بررسی کنید:

```bash
ollama list
```

در بررسی قبلی پروژه، `qwen2.5vl:7b` و `qwen3:8b` نصب بودند. برای اجرای محلی زیر از مدل موجود `qwen2.5vl:7b` استفاده می‌شود؛ نیازی به API پولی نیست.

### ۲. اجرای UI

برای اجرای release candidate staging در Terminal جدید، دقیقاً اجرا کنید:

```bash
cd /path/to/multimodal-pdf-knowledge-base
RAG_VECTOR_DB_PATH="$PWD/data/vector_db" \
RAG_COLLECTION_NAME=pdf_knowledge_base_staging \
RAG_PROCESSED_DIR="$PWD/data/processed/pdf" \
RAG_UI_DATA_DIR="$PWD/data/ui" \
RAG_UI_COLLECTION=pdf_knowledge_base_staging \
MCP_LLM_PROVIDER=ollama \
MCP_OLLAMA_MODEL=qwen3:8b \
MCP_OLLAMA_HOST=http://127.0.0.1:11434 \
GRADIO_ANALYTICS_ENABLED=False \
.venv/bin/python -m ui.app
```

این دستور از دیتابیس production مهاجرت‌داده‌شده استفاده می‌کند، تنظیمات فایل `.env` را تغییر نمی‌دهد و collection واقعی آن `pdf_knowledge_base_staging` است. Terminal را باز نگه دارید و آدرس زیر را در مرورگر باز کنید:

<http://127.0.0.1:7860>

برای فعال‌کردن reranking واقعی BGE فقط در profile `high_accuracy`، این دو متغیر را به همان فرمان staging بالا اضافه کنید:

```bash
RAG_RERANKER_MODEL_PATH="$PWD/.models/bge-reranker-v2-m3" \
RAG_RERANKER_DEVICE=mps
```

این مسیر اختیاری و کندتر است؛ benchmark held-out نشان داد که در release
default، formula-aware MinerU-only برای MRR و Recall@5 بهتر از reranking
cross-encoder بود.

نیازی به اجرای جداگانه MCP server یا Qdrant server نیست؛ UI از MCP client برای راه‌اندازی server استفاده می‌کند و Qdrant در حالت local است. برنامه را از مسیر پروژه اجرا کنید، نه با اجرای مستقیم `ui/app.py`.

### ۳. پرسیدن سؤال

سؤال را در کادر چت بنویسید و دکمه ارسال را بزنید. نمونه‌ها:

- «در کتاب Business Analytics، correlation analysis چگونه توضیح داده شده است؟ نام سند و صفحه را ذکر کن.»
- «فرمول موجود در سند را دقیقاً نقل کن و فرض‌ها و متغیرهای آن را توضیح بده.»
- «خارج از اسناد: یک متن کوتاه درباره یادگیری بنویس.»

سؤال‌های دانشی به مسیر retrieval فرستاده می‌شوند. سلام و درخواست‌های صریح خارج از اسناد retrieval لازم ندارند. پاسخ ممکن است اطلاعات مستند، پاسخ ترکیبی یا fallback دانش عمومی باشد؛ برچسب پاسخ و منابع را بررسی کنید. نبود نتیجه retrieval به معنای نبود فرمول در PDF نیست.

بارگذاری مدل‌ها باعث تأخیر می‌شود؛ پیغام‌های Terminal برای بررسی پیشرفت و خطاها مفیدند. هر سؤال فعلاً agent/MCP جدیدی می‌سازد. تاریخچه نمایش‌داده‌شده در UI به مدل ارسال نمی‌شود؛ بنابراین سؤال‌های بعدی را مستقل و با نام سند بنویسید.

### ۴. دیتابیس و قابلیت‌های فعلی

UI با متغیرهای `RAG_VECTOR_DB_PATH` و `RAG_PROCESSED_DIR` به production مهاجرت‌داده‌شده متصل می‌شود؛ اگر این متغیرها تنظیم نشوند، مسیر پیش‌فرض `data/vector_db` استفاده می‌شود. هیچ migration خودکاری انجام نمی‌شود. Dashboard از tab داخلی همان UI در دسترس است.

پاسخ‌های دانشی با retrieval و evidence validation اجرا می‌شوند. profile `high_accuracy` از cross-encoder محلی BGE استفاده می‌کند، درحالی‌که profileهای معمولی بدون هزینهٔ آن اجرا می‌شوند. Learning-to-Rank همچنان experimental است و تا زمانی که دادهٔ feedback معتبر کافی نباشد promoted نمی‌شود.

برای اجرای UI نیازی به اجرای [main.py](./main.py) نیست؛ آن مسیر پردازش و indexing است و می‌تواند خروجی‌ها و دیتابیس اصلی را تغییر دهد.

### ۵. توقف و رفع خطا

- توقف UI: در Terminal اجرای UI کلید `Ctrl+C` را بزنید.
- خطای اتصال Ollama: اجرای Ollama و آدرس `http://127.0.0.1:11434` را بررسی کنید.
- خطای model not found: خروجی `ollama list` را بررسی کنید و نام دقیق مدل نصب‌شده را در دستور اجرا قرار دهید.
- خطای module not found: مطمئن شوید از `.venv/bin/python` داخل پوشه پروژه استفاده می‌کنید.
- پورت 7860 اشغال است: اگر UI قبلی باز است، همان آدرس را استفاده کنید یا اجرای قبلی خود را با `Ctrl+C` متوقف کنید.
- خطای قفل Qdrant: فرایند CLI/MCP دیگری را که خودتان با همان دیتابیس اجرا کرده‌اید متوقف کنید؛ فایل lock یا دیتابیس را حذف نکنید. فعلاً درخواست‌های هم‌زمان نفرستید.
- خطای مدل embedding محلی: BGE-M3 باید در cache محلی موجود باشد؛ کد فعلی آن را با `local_files_only=True` بارگذاری می‌کند و خودکار دانلود نمی‌کند.

رابط فقط روی localhost اجرا می‌شود و `share=False` است.

### اجرای کوتاه در محیط ازقبل‌فعال‌شده

```bash
python -m ui.app
```

The UI delegates questions through the MCP agent. `gradio` sharing is
disabled and analytics are disabled in the application. The local UI and MCP
server must not be exposed publicly without authentication.

Optional extraction modes are available through
`extraction.extraction_router.ExtractionRouter`: `mineru`, `docling`, and
`hybrid`. MinerU remains the existing production extraction path; Docling
results retain extractor provenance and are not assumed to be more accurate.

For safe validation, run the focused regression suite with the configured
Python environment:

```bash
python -m unittest discover -s tests -p 'test_*.py'
```

Do not reindex the production Qdrant database until the staging report and a
manual approval confirm that changed and stale vectors are understood.

## وضعیت انتشار

آخرین release candidate پس از تأیید و migration در
`data/vector_db` و metadata متناظر در `data/processed/pdf` فعال است. نسخهٔ اصلی
rollback در `data/vector_db_rollback_v1_beta` و backup مستقل در
`data/backups/production_snapshot_v1_beta_20261209` نگه‌داری می‌شود. اعتبارسنجی محلی اخیر شامل ۱۵۳ تست
موفق، `compileall` موفق، `pip check` موفق و `git diff --check` موفق بوده است.
این پروژه هنوز production-ready اعلام نمی‌شود، چون دقت retrieval و OCR ریاضی
به targetهای پذیرش نرسیده‌اند و هشدارهای lifecycle در اجرای کامل باقی است.

مهاجرت production انجام شده و با smoke test محلی تأیید شده است. انتشار GitHub
به‌دلیل وجود یک backup قدیمیِ Qdrant که پیش‌تر در تاریخچهٔ repository tracked
شده، فعلاً متوقف است؛ حذف آن از history نیازمند تصمیم امنیتی جداگانه است. برای اجرای رابط کاربری از دستور بخش بالا
استفاده کنید؛ Dashboard در tab داخلی همان UI در دسترس است.

## اجرای دائمی release

پس از آماده‌سازی محیط محلی، لانچر رسمی را اجرا کنید:

```bash
./start.sh
```

لانچر به‌صورت پیش‌فرض به production Qdrant محلی، collection
`pdf_knowledge_base_staging` و مدل `qwen3:8b` متصل می‌شود. Chatbot در
`http://127.0.0.1:7860/` و Dashboard در tab داخلی `Dashboard` همان رابط در دسترس
است. برای محیطی که `.venv` کنار پروژه نیست، مسیر interpreter را با
`PYTHON_BIN=/path/to/python ./start.sh` تنظیم کنید.

در release `v1.0.0-beta`، مسیرهای خصوصی، database، PDF، embedding و model weight
از تاریخچهٔ منتشرشده حذف شده‌اند. backup محلی production و backup تاریخچهٔ Git
خارج از repository نگه‌داری می‌شوند و نباید به GitHub اضافه شوند.
