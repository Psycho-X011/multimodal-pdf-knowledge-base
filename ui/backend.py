"""Schema-negotiated MCP access; never silently ignore UI settings."""
import asyncio
import json
import hashlib
import os
import shutil
import uuid
import threading
import time
from pathlib import Path
from mcp_server.client import MCPClient


MAX_UPLOAD_BYTES = 50 * 1024 * 1024


async def _close_async_resource(resource):
    """Close MCP resources in the task that entered their cancel scope.

    AnyIO/stdio MCP contexts bind their cancel scope to the entering task;
    scheduling ``close`` in a new task raises a cross-task cancel-scope error.
    Direct awaiting also gives the context a chance to reap the subprocess.
    """
    await resource.close()


def require_staging():
    path = os.getenv('RAG_VECTOR_DB_PATH', '')
    collection = os.getenv('RAG_COLLECTION_NAME', '')
    if not path or not collection:
        raise RuntimeError('Unavailable: configure RAG_VECTOR_DB_PATH and RAG_COLLECTION_NAME for staging.')
    if Path(path).resolve() == Path('data/vector_db').resolve() or collection == 'pdf_knowledge_base':
        raise RuntimeError('Production vector storage is not allowed in this UI.')


def streaming_capability(provider=None):
    """Describe provider streaming separately from the buffered MCP boundary."""
    provider = provider or os.getenv('MCP_LLM_PROVIDER', 'unknown')
    try:
        from llm.llm_factory import create_llm_provider
        instance = create_llm_provider(provider_env='MCP_LLM_PROVIDER', provider_name=provider)
        supported = callable(getattr(instance, 'stream_generate', None))
        instance.close()
        reason = ('Provider exposes streaming generation. The current MCP/UI path remains '
                  'buffered until citations and structured validation complete.' if supported else
                  'Provider does not expose a streaming interface; token streaming is unavailable.')
        return {'provider': provider, 'supported': supported,
                'ui_streaming': False, 'reason': reason}
    except Exception as exc:
        return {'provider': provider, 'supported': False,
                'reason': f'Streaming unavailable: {exc}'}


async def inspect_api():
    require_staging()
    client = MCPClient()
    try:
        await client.connect()
        tools = await client.list_tools()
        schema = next((t.inputSchema for t in tools if t.name == 'ask_pdf'), {})
        return schema.get('properties', {})
    finally:
        await _close_async_resource(client)


async def ask_pdf(question, settings):
    require_staging()
    client = MCPClient()
    try:
        await client.connect()
        tools = await client.list_tools()
        schema = next((t.inputSchema for t in tools if t.name == 'ask_pdf'), None)
        if schema is None:
            raise RuntimeError('ask_pdf is unavailable on the MCP server.')
        properties = schema.get('properties', {})
        arguments = {'question': question}
        for name, value in settings.items():
            if value not in (None, '', 'Server default'):
                if name not in properties:
                    raise ValueError(f'{name} is unavailable in the MCP API.')
                arguments[name] = value
        raw = await client.call_tool('ask_pdf', arguments)
        try:
            result = json.loads(raw)
        except (ValueError, TypeError) as exc:
            raise RuntimeError('MCP returned an unstructured response: ' + str(raw)) from exc
        if not isinstance(result, dict) or not isinstance(result.get('answer'), str):
            raise RuntimeError('MCP response has no answer: ' + str(result))
        return result
    finally:
        await _close_async_resource(client)


def stage_pdf(source, root):
    if not source:
        return 'Select a PDF first.'
    path = Path(source)
    if path.is_symlink() or not path.is_file() or path.suffix.lower() != '.pdf':
        raise ValueError('Only regular PDF files are accepted.')
    if path.stat().st_size > MAX_UPLOAD_BYTES:
        raise ValueError('PDF exceeds the 50 MiB upload limit.')
    validate_pdf(path)
    root = Path(root)
    root.mkdir(parents=True, exist_ok=True)
    destination = root / (uuid.uuid4().hex + '.pdf')
    with path.open('rb') as src, destination.open('xb') as dst:
        shutil.copyfileobj(src, dst)
    return f'Saved locally as {destination.name}. Ready to process.'


def validate_pdf(path):
    """Validate a literal local PDF before it enters the staging pipeline."""
    path = Path(path)
    if path.is_symlink() or not path.is_file() or path.suffix.lower() != '.pdf':
        raise ValueError('Only regular PDF files are accepted.')
    if path.stat().st_size > MAX_UPLOAD_BYTES:
        raise ValueError('PDF exceeds the 50 MiB upload limit.')
    with path.open('rb') as stream:
        if stream.read(5) != b'%PDF-':
            raise ValueError('File does not have a PDF signature.')
    # Header validation is always available; parser validation is an additional
    # guard when PyMuPDF is installed, without making the UI import-dependent.
    try:
        import fitz
        document = fitz.open(str(path))
        try:
            if document.page_count < 1:
                raise ValueError('PDF contains no pages.')
        finally:
            document.close()
    except ImportError:
        pass
    except ValueError:
        raise
    except Exception as exc:
        raise ValueError(f'PDF parser rejected the file: {exc}') from exc
    return {'path': str(path), 'size': path.stat().st_size,
            'sha256': _sha256(path)}


def _sha256(path, chunk_size=1024 * 1024):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for chunk in iter(lambda: stream.read(chunk_size), b''):
            digest.update(chunk)
    return digest.hexdigest()


class StagingPipeline:
    """UI-owned, resumable PDF ingestion pipeline.

    All storage is supplied by the caller and is rejected when it points at the
    production defaults. Collaborators are injectable to make every stage
    deterministic in tests and to avoid loading BGE/Docling at UI import time.
    """

    STAGES = ('validate', 'extract', 'math_ocr', 'chunk', 'embed', 'upsert', 'verify')

    def __init__(self, root, store, *, collection='pdf_knowledge_base_staging',
                 extractor_factory=None, ocr_factory=None, embedder_factory=None,
                 qdrant_factory=None):
        self.root = Path(root)
        self.store = store
        self.collection = collection
        self.extractor_factory = extractor_factory
        self.ocr_factory = ocr_factory
        self.embedder_factory = embedder_factory
        self.qdrant_factory = qdrant_factory
        self._cancel = set()
        self._lock = threading.Lock()
        if collection == 'pdf_knowledge_base' or self.root.resolve() == Path('data/vector_db').resolve():
            raise RuntimeError('Production vector storage is not allowed in this UI.')
        self.uploads = self.root / 'uploads'
        self.processed = self.root / 'processed'
        self.manifests = self.root / 'manifests'
        for directory in (self.uploads, self.processed, self.manifests):
            directory.mkdir(parents=True, exist_ok=True)
        for job in self.store.jobs():
            if job['status'] == 'running':
                self.store.update_job(job['id'], status='recoverable', message='Interrupted; safe to resume.')

    def cancel(self, job_id):
        with self._lock:
            self._cancel.add(job_id)
        self.store.request_cancel(job_id)

    def _check_cancel(self, job_id):
        job = self.store.job(job_id)
        if job and (job['cancel_requested'] or job_id in self._cancel):
            self.store.update_job(job_id, status='cancelled', stage='cancelled', message='Cancelled; no vector write was performed.')
            raise PipelineCancelled('Ingestion cancelled.')

    def _progress(self, job_id, stage, index):
        self._check_cancel(job_id)
        progress = round(index / len(self.STAGES), 3)
        self.store.update_job(job_id, status='running', stage=stage, progress=progress,
                              message=f'{stage} ({int(progress * 100)}%)')

    def upload(self, source):
        info = validate_pdf(source)
        destination = self.uploads / f'{info["sha256"][:16]}-{Path(source).name}'
        if not destination.exists():
            shutil.copyfile(source, destination)
        return {'path': str(destination), 'filename': destination.name, **info}

    def run(self, source, *, extractor='mineru', document=None, progress=None):
        staged = self.upload(source) if Path(source).parent != self.uploads else validate_pdf(source)
        source_path = Path(staged['path'])
        document = document or source_path.stem
        prior = self.store.find_indexed_job(staged['sha256'], document)
        if prior:
            return {'job_id': prior['id'], 'status': 'duplicate', 'document': document,
                    'message': 'Already indexed; deterministic identity preserved.',
                    'manifest': json.loads(prior['manifest']) if prior['manifest'] else None}
        job_id = uuid.uuid4().hex
        self.store.create_job(job_id, str(source_path), staged['sha256'], document, extractor)
        report = progress or (lambda item: None)
        try:
            self._progress(job_id, 'validate', 1); report(self.store.job(job_id))
            extracted = self._extract(source_path, extractor)
            self._progress(job_id, 'extract', 2); report(self.store.job(job_id))
            self._apply_math_ocr(extracted, source_path, job_id)
            self._progress(job_id, 'math_ocr', 3); report(self.store.job(job_id))
            chunks = self._chunk(extracted, source_path)
            self._progress(job_id, 'chunk', 4); report(self.store.job(job_id))
            if not chunks:
                raise ValueError('Extraction produced no indexable chunks.')
            embeddings = self._embed(chunks)
            self._progress(job_id, 'embed', 5); report(self.store.job(job_id))
            qdrant = self._qdrant(len(embeddings[0]))
            try:
                written = qdrant.upsert_chunks(chunks, embeddings)
                self._progress(job_id, 'upsert', 6); report(self.store.job(job_id))
                expected = [chunk['chunk_id'] for chunk in chunks]
                verification = qdrant.verify_document_index(document, expected)
                if not verification['consistent']:
                    raise RuntimeError(f'Staging index verification failed: {verification}')
                manifest = {'document': document, 'source_sha256': staged['sha256'],
                            'extractor': extractor, 'chunk_ids': expected,
                            'chunk_count': len(chunks), 'written': written,
                            'verification': verification, 'embedding_model': 'BAAI/bge-m3'}
                manifest.update({
                    'extractor_provenance': extracted.get('extractor_provenance', {
                        'mode': extracted.get('extractor'),
                        'sources': [extracted.get('extractor')],
                    }),
                    'uncertain_block_count': sum(
                        bool(item.get('uncertain')) for item in extracted.get('blocks', [])
                    ),
                    'reconciliation': extracted.get('metadata', {}).get('reconciliation'),
                    'router_version': extracted.get('metadata', {}).get('router_version'),
                })
                manifest_path = self.manifests / f'{document}-{staged["sha256"][:16]}.json'
                manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding='utf-8')
                self._progress(job_id, 'verify', 7)
                self.store.update_job(job_id, status='complete', progress=1.0, message='Indexed and verified.',
                                      manifest=json.dumps(manifest, ensure_ascii=False))
                report(self.store.job(job_id))
                return {'job_id': job_id, 'status': 'complete', **manifest}
            finally:
                close = getattr(qdrant, 'close', None)
                if callable(close):
                    close()
        except PipelineCancelled:
            report(self.store.job(job_id)); raise
        except Exception as exc:
            self.store.update_job(job_id, status='error', stage='error', error=str(exc), message='Recoverable ingestion error.')
            report(self.store.job(job_id))
            raise

    def _extract(self, path, extractor):
        if self.extractor_factory:
            return self.extractor_factory(extractor, processed_root=self.processed).extract(path)
        from extraction.extraction_router import ExtractionRouter
        return ExtractionRouter(processed_root=self.processed).extract(path, mode=extractor)

    def _apply_math_ocr(self, extracted, source_path, job_id):
        ocr = self.ocr_factory() if self.ocr_factory else None
        for item in extracted.get('blocks', []):
            if not item.get('requires_math_ocr'):
                continue
            self._check_cancel(job_id)
            image = item.get('image_source') or item.get('image')
            if not ocr or not image:
                item['ocr_status'] = 'unavailable'
                continue
            image_path = Path(image)
            if not image_path.is_absolute():
                image_path = source_path.parent / image_path
            result = ocr.recognize(image_path, page=item.get('page'), provenance=item.get('provenance'))
            item['ocr'] = result
            if result.get('latex'):
                item['content'] = result['latex']
                item['type'] = 'equation'

    def _chunk(self, extracted, source_path):
        from processing.chunker import ContentChunker
        chunker = ContentChunker()
        chunker.document_name = extracted.get('document') or source_path.stem
        chunker.source = extracted.get('source_file') or source_path.name
        blocks = [item for item in extracted.get('blocks', [])
                  if item.get('conflict_selected', True)]
        for index, item in enumerate(blocks):
            chunker.add_structured_block(item, int(item.get('page', 1)), block_index=index)
        chunker.flush_text()
        seen = {}
        for index, chunk in enumerate(chunker.chunks):
            metadata = chunk.setdefault('metadata', {})
            occurrence_key = json.dumps([chunker.document_name, chunk['content'], metadata.get('page_start'), chunk['content_type']], sort_keys=True)
            occurrence = seen.get(occurrence_key, 0)
            seen[occurrence_key] = occurrence + 1
            chunk['chunk_id'] = chunker.generate_chunk_id(index, chunk['content'], metadata, occurrence)
        return chunker.chunks

    def _embed(self, chunks):
        embedder = self.embedder_factory() if self.embedder_factory else __import__('intelligence.embedding_manager', fromlist=['EmbeddingManager']).EmbeddingManager(model_name='BAAI/bge-m3')
        values = embedder.embed_chunks(chunks)
        return [value.tolist() if hasattr(value, 'tolist') else list(value) for value in values]

    def _qdrant(self, dimension):
        if self.qdrant_factory:
            return self.qdrant_factory(dimension)
        from vector_store.qdrant_manager import QdrantManager
        return QdrantManager(storage_path=self.root / 'qdrant', collection_name=self.collection, vector_size=dimension)


class PipelineCancelled(RuntimeError):
    pass
