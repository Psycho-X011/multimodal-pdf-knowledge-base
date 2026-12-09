import json
import tempfile
import unittest
from pathlib import Path

from ui.backend import StagingPipeline, streaming_capability, validate_pdf
from ui.app import create_app
from ui.store import ChatStore


class FakeExtractor:
    def __init__(self, blocks):
        self.blocks = blocks

    def extract(self, path):
        return {'schema_version': '1', 'document': Path(path).stem,
                'source_file': Path(path).name, 'extractor': 'fake',
                'blocks': list(self.blocks)}


class FakeEmbedder:
    def embed_chunks(self, chunks):
        return [[float(index + 1), 1.0] for index, _ in enumerate(chunks)]


class FakeQdrant:
    def __init__(self, dimension):
        self.dimension = dimension
        self.ids = set()

    def upsert_chunks(self, chunks, embeddings):
        assert all(len(vector) == self.dimension for vector in embeddings)
        self.ids.update(chunk['chunk_id'] for chunk in chunks)
        return len(chunks)

    def verify_document_index(self, document, expected):
        actual = set(expected) & self.ids
        return {'document': document, 'expected_count': len(expected),
                'actual_count': len(actual), 'missing_chunk_ids': [],
                'stale_chunk_ids': [], 'duplicate_chunk_count': 0,
                'consistent': actual == set(expected)}


def make_pdf(path):
    try:
        import fitz
    except ImportError:
        path.write_bytes(b'%PDF-1.7\nminimal test fixture\n')
        return
    document = fitz.open()
    page = document.new_page()
    page.insert_text((72, 72), 'A safe local UI smoke PDF.')
    document.save(str(path))
    document.close()


class UIv22Tests(unittest.TestCase):
    def test_pdf_validation_and_pipeline_smoke(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            pdf = root / 'smoke.pdf'
            make_pdf(pdf)
            info = validate_pdf(pdf)
            self.assertEqual(info['path'], str(pdf))
            store = ChatStore(root / 'ui.sqlite3')
            pipeline = StagingPipeline(
                root / 'staging', store,
                extractor_factory=lambda name, **_: FakeExtractor([
                    {'type': 'text', 'content': 'A staged fact.', 'page': 1,
                     'provenance': name},
                    {'type': 'equation', 'content': 'x = y', 'page': 1,
                     'provenance': name},
                ]),
                embedder_factory=FakeEmbedder,
                qdrant_factory=FakeQdrant,
            )
            progress = []
            result = pipeline.run(pdf, extractor='docling', progress=progress.append)
            self.assertEqual(result['status'], 'complete')
            self.assertEqual(result['chunk_count'], 2)
            self.assertTrue(result['verification']['consistent'])
            self.assertEqual(progress[-1]['progress'], 1.0)
            duplicate = pipeline.run(pdf, extractor='docling')
            self.assertEqual(duplicate['status'], 'duplicate')
            self.assertEqual(len(store.jobs()), 1)

    def test_interrupted_job_is_recoverable_and_cancel_is_persisted(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            store = ChatStore(root / 'ui.sqlite3')
            store.create_job('job-1', 'a.pdf', 'hash', 'a', 'mineru', status='running', stage='embed')
            pipeline = StagingPipeline(root / 'staging', store)
            self.assertEqual(store.job('job-1')['status'], 'recoverable')
            pipeline.cancel('job-1')
            job = store.job('job-1')
            self.assertEqual(job['cancel_requested'], 1)

    def test_streaming_reports_capability_reason(self):
        result = streaming_capability('not-a-configured-provider')
        self.assertIn('supported', result)
        self.assertIsInstance(result['reason'], str)

    def test_settings_feedback_and_manifest_are_persistent(self):
        with tempfile.TemporaryDirectory() as directory:
            store = ChatStore(Path(directory) / 'ui.sqlite3')
            chat = store.new('v22')
            store.save_settings(chat, document='smoke', answer_mode='pdf_only',
                                model='local', provider='ollama')
            self.assertEqual(store.settings(chat)['answer_mode'], 'pdf_only')
            store.add_feedback(chat, 'q', ['chunk'], 'correct_answer')
            with store.connect() as db:
                self.assertEqual(db.execute('SELECT COUNT(*) FROM ui_feedback').fetchone()[0], 1)

    def test_delete_is_persistent_and_does_not_remove_feedback(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'ui.sqlite3'
            store = ChatStore(path)
            first = store.new('first')
            second = store.new('second')
            store.save(first, 'q', {'answer': 'a'}, 0.1)
            store.add_feedback(first, 'q', ['chunk'], 'correct_answer')
            store.delete(first)

            reopened = ChatStore(path)
            self.assertNotIn(first, [ident for _, ident in reopened.chats()])
            self.assertIn(second, [ident for _, ident in reopened.chats()])
            self.assertEqual(reopened.turns(first), [])
            with reopened.connect() as db:
                self.assertEqual(db.execute('SELECT COUNT(*) FROM ui_feedback').fetchone()[0], 1)

    def test_clear_all_is_persistent_and_preserves_feedback(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'ui.sqlite3'
            store = ChatStore(path)
            first = store.new('first')
            second = store.new('second')
            store.add_feedback(first, 'q', ['chunk'], 'incomplete_answer')
            store.clear_all()

            reopened = ChatStore(path)
            self.assertEqual(reopened.chats(), [])
            self.assertEqual(reopened.turns(first), [])
            self.assertEqual(reopened.turns(second), [])
            with reopened.connect() as db:
                self.assertEqual(db.execute('SELECT COUNT(*) FROM ui_feedback').fetchone()[0], 1)

    def test_ui_exposes_chat_management_and_confirmation_controls(self):
        with tempfile.TemporaryDirectory() as directory:
            config = create_app(directory).get_config_file()
            values = {component.get('props', {}).get('value')
                      for component in config.get('components', [])
                      if isinstance(component.get('props', {}).get('value'), str)}
            self.assertTrue({'New chat', 'Delete chat', 'Clear all chat history',
                             'Confirm permanent deletion', 'Cancel'} <= values)


if __name__ == '__main__':
    unittest.main()
