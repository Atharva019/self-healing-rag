import sqlite3
from datetime import datetime, timezone
from pathlib import Path
from uuid import uuid4


class MetadataStore:
    def __init__(self, path: Path):
        path.parent.mkdir(parents=True, exist_ok=True)
        self.path = path
        with sqlite3.connect(path) as db:
            db.execute("""CREATE TABLE IF NOT EXISTS documents (
                id TEXT PRIMARY KEY, filename TEXT NOT NULL, ingested_at TEXT NOT NULL,
                chunk_count INTEGER NOT NULL, user_id TEXT NOT NULL)""")
            if "user_id" not in {row[1] for row in db.execute("PRAGMA table_info(documents)")}:
                # Pre-auth uploads have no verified owner. Keep them quarantined.
                db.execute("ALTER TABLE documents ADD COLUMN user_id TEXT")

    def add_document(self, filename: str, chunk_count: int, user_id: str, write_vectors=None,
                     rollback_vectors=None) -> dict:
        record = {"document_id": str(uuid4()), "filename": filename,
                  "ingested_at": datetime.now(timezone.utc).isoformat(), "chunk_count": chunk_count}
        try:
            with sqlite3.connect(self.path, timeout=30) as db:
                db.execute("INSERT INTO documents VALUES (?, ?, ?, ?, ?)", (*record.values(), user_id))
                if write_vectors:
                    write_vectors(record["document_id"])
        except Exception:
            if rollback_vectors:
                rollback_vectors(record["document_id"])
            raise
        return record

    def list_documents(self, user_id: str) -> list[dict]:
        with sqlite3.connect(self.path) as db:
            db.row_factory = sqlite3.Row
            rows = db.execute("""SELECT id AS document_id, filename, ingested_at, chunk_count
                FROM documents WHERE user_id = ? ORDER BY ingested_at DESC""", (user_id,))
            return [dict(r) for r in rows]

    def get_document(self, document_id: str, user_id: str) -> dict | None:
        with sqlite3.connect(self.path) as db:
            db.row_factory = sqlite3.Row
            row = db.execute("""SELECT id AS document_id, filename, ingested_at, chunk_count
                FROM documents WHERE id = ? AND user_id = ?""", (document_id, user_id)).fetchone()
            return dict(row) if row else None

    def delete_document(self, document_id: str, user_id: str) -> bool:
        with sqlite3.connect(self.path) as db:
            cursor = db.execute("DELETE FROM documents WHERE id = ? AND user_id = ?", (document_id, user_id))
        return cursor.rowcount > 0
