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
                chunk_count INTEGER NOT NULL)""")

    def add_document(self, filename: str, chunk_count: int) -> dict:
        record = {"document_id": str(uuid4()), "filename": filename,
                  "ingested_at": datetime.now(timezone.utc).isoformat(), "chunk_count": chunk_count}
        with sqlite3.connect(self.path) as db:
            db.execute("INSERT INTO documents VALUES (?, ?, ?, ?)", tuple(record.values()))
        return record

    def list_documents(self) -> list[dict]:
        with sqlite3.connect(self.path) as db:
            rows = db.execute("SELECT id, filename, ingested_at, chunk_count FROM documents ORDER BY ingested_at DESC").fetchall()
        return [dict(document_id=r[0], filename=r[1], ingested_at=r[2], chunk_count=r[3]) for r in rows]

    def get_document(self, document_id: str) -> dict | None:
        with sqlite3.connect(self.path) as db:
            row = db.execute("SELECT id, filename, ingested_at, chunk_count FROM documents WHERE id = ?",
                             (document_id,)).fetchone()
        return dict(document_id=row[0], filename=row[1], ingested_at=row[2], chunk_count=row[3]) if row else None

    def delete_document(self, document_id: str) -> bool:
        with sqlite3.connect(self.path) as db:
            cursor = db.execute("DELETE FROM documents WHERE id = ?", (document_id,))
        return cursor.rowcount > 0
