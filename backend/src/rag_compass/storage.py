"""Small SQLite persistence layer for the first runnable baseline."""

from collections.abc import Iterator
from contextlib import contextmanager
import json
import sqlite3
from pathlib import Path
from typing import Any


class SQLiteStore:
    def __init__(self, database_path: Path) -> None:
        self.database_path = Path(database_path)
        self.database_path.parent.mkdir(parents=True, exist_ok=True)
        self._initialize()

    def _connect(self) -> sqlite3.Connection:
        connection = sqlite3.connect(self.database_path, timeout=30)
        connection.row_factory = sqlite3.Row
        connection.execute("PRAGMA foreign_keys = ON")
        return connection

    @contextmanager
    def _connection(self) -> Iterator[sqlite3.Connection]:
        connection = self._connect()
        try:
            with connection:
                yield connection
        finally:
            connection.close()

    def _initialize(self) -> None:
        with self._connection() as db:
            db.executescript(
                """
                CREATE TABLE IF NOT EXISTS documents (
                    document_id TEXT PRIMARY KEY,
                    filename TEXT NOT NULL,
                    page_count INTEGER NOT NULL,
                    created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
                );
                CREATE TABLE IF NOT EXISTS chunks (
                    chunk_id TEXT PRIMARY KEY,
                    document_id TEXT NOT NULL REFERENCES documents(document_id) ON DELETE CASCADE,
                    page_number INTEGER NOT NULL,
                    chunk_index INTEGER NOT NULL,
                    text TEXT NOT NULL,
                    embedding_json TEXT NOT NULL
                );
                CREATE INDEX IF NOT EXISTS idx_chunks_document ON chunks(document_id);
                """
            )

    def add_document(
        self,
        document_id: str,
        filename: str,
        page_count: int,
        chunks: list[dict[str, Any]],
    ) -> None:
        with self._connection() as db:
            db.execute(
                "INSERT INTO documents(document_id, filename, page_count) VALUES (?, ?, ?)",
                (document_id, filename, page_count),
            )
            db.executemany(
                """INSERT INTO chunks
                   (chunk_id, document_id, page_number, chunk_index, text, embedding_json)
                   VALUES (?, ?, ?, ?, ?, ?)""",
                [
                    (
                        item["chunk_id"],
                        document_id,
                        item["page_number"],
                        item["chunk_index"],
                        item["text"],
                        json.dumps(item["embedding"]),
                    )
                    for item in chunks
                ],
            )

    def list_documents(self) -> list[dict[str, Any]]:
        with self._connection() as db:
            rows = db.execute(
                """SELECT d.document_id, d.filename, d.page_count,
                          COUNT(c.chunk_id) AS chunk_count
                   FROM documents d LEFT JOIN chunks c ON c.document_id = d.document_id
                   GROUP BY d.document_id ORDER BY d.created_at DESC"""
            ).fetchall()
            return [dict(row) for row in rows]

    def get_chunks(self, document_ids: list[str] | None = None) -> list[dict[str, Any]]:
        query = """SELECT c.chunk_id, c.document_id, d.filename, c.page_number,
                          c.chunk_index, c.text, c.embedding_json
                   FROM chunks c JOIN documents d ON d.document_id = c.document_id"""
        params: list[str] = []
        if document_ids is not None:
            if not document_ids:
                return []
            placeholders = ",".join("?" for _ in document_ids)
            query += f" WHERE c.document_id IN ({placeholders})"
            params.extend(document_ids)
        query += " ORDER BY c.document_id, c.chunk_index"
        with self._connection() as db:
            rows = db.execute(query, params).fetchall()
            result = []
            for row in rows:
                item = dict(row)
                item["embedding"] = json.loads(item.pop("embedding_json"))
                result.append(item)
            return result

    def delete_document(self, document_id: str) -> bool:
        with self._connection() as db:
            cursor = db.execute("DELETE FROM documents WHERE document_id = ?", (document_id,))
            return cursor.rowcount > 0
