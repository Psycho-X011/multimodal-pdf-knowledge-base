"""Local SQLite conversations and observed request metrics."""
import json
import sqlite3
import uuid
from pathlib import Path
from contextlib import contextmanager


class ChatStore:
    def __init__(self, path):
        self.path = str(path)
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        with self.connect() as db:
            db.executescript('''
                CREATE TABLE IF NOT EXISTS chats(id TEXT PRIMARY KEY, title TEXT NOT NULL);
                CREATE TABLE IF NOT EXISTS turns(id INTEGER PRIMARY KEY, chat_id TEXT NOT NULL
                    REFERENCES chats(id) ON DELETE CASCADE, question TEXT, result TEXT,
                    latency REAL, status TEXT NOT NULL);
                CREATE TABLE IF NOT EXISTS ingestion_jobs(
                    id TEXT PRIMARY KEY, source TEXT NOT NULL, sha256 TEXT NOT NULL,
                    document TEXT NOT NULL, extractor TEXT NOT NULL, status TEXT NOT NULL,
                    stage TEXT NOT NULL, progress REAL NOT NULL DEFAULT 0,
                    message TEXT NOT NULL DEFAULT '', error TEXT, cancel_requested INTEGER NOT NULL DEFAULT 0,
                    manifest TEXT, created_at REAL NOT NULL, updated_at REAL NOT NULL);
                CREATE INDEX IF NOT EXISTS ingestion_jobs_sha ON ingestion_jobs(sha256);
                CREATE TABLE IF NOT EXISTS ui_feedback(
                    id INTEGER PRIMARY KEY AUTOINCREMENT, chat_id TEXT, question TEXT,
                    chunk_ids TEXT NOT NULL, category TEXT NOT NULL, citation TEXT,
                    model_version TEXT, created_at REAL NOT NULL);
                CREATE TABLE IF NOT EXISTS chat_settings(
                    chat_id TEXT PRIMARY KEY REFERENCES chats(id) ON DELETE CASCADE,
                    document TEXT, answer_mode TEXT NOT NULL DEFAULT 'pdf_first',
                    model TEXT, provider TEXT);
            ''')

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_value, traceback):
        # The store does not retain a connection; each operation owns its
        # connection with a context manager.
        return False

    @contextmanager
    def connect(self):
        """Yield and always close one short-lived SQLite connection."""
        db = sqlite3.connect(self.path, timeout=10)
        try:
            db.execute('PRAGMA foreign_keys=ON')
            yield db
            db.commit()
        except BaseException:
            db.rollback()
            raise
        finally:
            db.close()

    def new(self, title='New chat'):
        ident = uuid.uuid4().hex
        with self.connect() as db:
            db.execute('INSERT INTO chats VALUES (?, ?)', (ident, title.strip() or 'New chat'))
        return ident

    def chats(self):
        with self.connect() as db:
            return db.execute('SELECT title, id FROM chats ORDER BY rowid DESC').fetchall()

    def rename(self, ident, title):
        if not title.strip():
            raise ValueError('Enter a nonempty chat name.')
        with self.connect() as db:
            db.execute('UPDATE chats SET title=? WHERE id=?', (title.strip(), ident))

    def delete(self, ident):
        with self.connect() as db:
            db.execute('DELETE FROM chats WHERE id=?', (ident,))

    def clear_all(self):
        """Permanently remove every conversation and its turns.

        Feedback, ingestion jobs, PDFs, vectors, embeddings, and model files
        live in separate tables/directories and are intentionally untouched.
        ``ON DELETE CASCADE`` removes only chat-owned turns/settings.
        """
        with self.connect() as db:
            db.execute('DELETE FROM chats')

    def save(self, ident, question, result, latency, status='complete'):
        with self.connect() as db:
            db.execute('INSERT INTO turns(chat_id,question,result,latency,status) VALUES(?,?,?,?,?)',
                       (ident, question, json.dumps(result, ensure_ascii=False), latency, status))

    def turns(self, ident):
        with self.connect() as db:
            return [(q, json.loads(r), s) for q, r, s in db.execute(
                'SELECT question,result,status FROM turns WHERE chat_id=? ORDER BY id', (ident,))]

    def metrics(self):
        with self.connect() as db:
            rows = db.execute('SELECT result,latency,status FROM turns').fetchall()
        results = [json.loads(r) for r, _, s in rows if s == 'complete']
        latencies = [t for _, t, s in rows if s == 'complete' and t is not None]
        return {'requests_stored': len(rows), 'completed': len(results),
                'errors': sum(s == 'error' for _, _, s in rows),
                'mean_latency_seconds': sum(latencies)/len(latencies) if latencies else None,
                'returned_source_count': sum(len(r.get('sources', [])) for r in results),
                'retrieval_attempts': sum(r['retrieval_attempts'] for r in results
                                          if isinstance(r.get('retrieval_attempts'), int))
                                      if any('retrieval_attempts' in r for r in results) else None,
                'citation_count': sum(r['citation_count'] for r in results
                                      if isinstance(r.get('citation_count'), int))
                                  if any('citation_count' in r for r in results) else None,
                'quality': 'Unavailable: no labeled evaluation or answer annotations.',
                'scope': 'Stored UI turns only; deleting a chat removes its measurements. '
                         'Source count is not citation accuracy; null means unavailable.'}

    def create_job(self, job_id, source, sha256, document, extractor, *, status='queued', stage='queued'):
        import time
        now = time.time()
        with self.connect() as db:
            db.execute('''INSERT INTO ingestion_jobs
                (id,source,sha256,document,extractor,status,stage,progress,created_at,updated_at)
                VALUES(?,?,?,?,?,?,?,?,?,?)''',
                       (job_id, str(source), sha256, document, extractor, status, stage, 0.0, now, now))

    def update_job(self, job_id, *, status=None, stage=None, progress=None, message=None,
                   error=None, manifest=None, cancel_requested=None):
        import time
        fields, values = [], []
        for name, value in (('status', status), ('stage', stage), ('progress', progress),
                            ('message', message), ('error', error), ('manifest', manifest),
                            ('cancel_requested', cancel_requested)):
            if value is not None:
                fields.append(f'{name}=?')
                values.append(value)
        if not fields:
            return
        fields.append('updated_at=?')
        values.extend([time.time(), job_id])
        with self.connect() as db:
            db.execute(f'UPDATE ingestion_jobs SET {", ".join(fields)} WHERE id=?', values)

    def job(self, job_id):
        with self.connect() as db:
            row = db.execute('SELECT * FROM ingestion_jobs WHERE id=?', (job_id,)).fetchone()
            if row is None:
                return None
            names = [item[1] for item in db.execute('PRAGMA table_info(ingestion_jobs)')]
        return dict(zip(names, row))

    def jobs(self):
        with self.connect() as db:
            rows = db.execute('SELECT id FROM ingestion_jobs ORDER BY created_at DESC').fetchall()
        return [self.job(row[0]) for row in rows]

    def find_indexed_job(self, sha256, document=None):
        query = 'SELECT id FROM ingestion_jobs WHERE sha256=? AND status=?'
        args = [sha256, 'complete']
        if document:
            query += ' AND document=?'
            args.append(document)
        query += ' ORDER BY updated_at DESC LIMIT 1'
        with self.connect() as db:
            row = db.execute(query, args).fetchone()
        return self.job(row[0]) if row else None

    def request_cancel(self, job_id):
        self.update_job(job_id, cancel_requested=1, message='Cancellation requested.')

    def add_feedback(self, chat_id, question, chunk_ids, category, citation='', model_version=''):
        with self.connect() as db:
            db.execute('''INSERT INTO ui_feedback(chat_id,question,chunk_ids,category,citation,model_version,created_at)
                          VALUES(?,?,?,?,?,?,strftime('%s','now'))''',
                       (chat_id, question, json.dumps(chunk_ids), category, citation, model_version))

    def settings(self, chat_id):
        with self.connect() as db:
            row = db.execute('SELECT document,answer_mode,model,provider FROM chat_settings WHERE chat_id=?', (chat_id,)).fetchone()
        return ({'document': row[0], 'answer_mode': row[1], 'model': row[2], 'provider': row[3]}
                if row else {'document': None, 'answer_mode': 'pdf_first', 'model': None, 'provider': None})

    def save_settings(self, chat_id, *, document=None, answer_mode='pdf_first', model=None, provider=None):
        with self.connect() as db:
            db.execute('''INSERT INTO chat_settings(chat_id,document,answer_mode,model,provider) VALUES(?,?,?,?,?)
                          ON CONFLICT(chat_id) DO UPDATE SET document=excluded.document,
                          answer_mode=excluded.answer_mode, model=excluded.model, provider=excluded.provider''',
                       (chat_id, document, answer_mode, model, provider))
