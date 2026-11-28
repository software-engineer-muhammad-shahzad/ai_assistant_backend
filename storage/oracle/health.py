"""Database health check."""
from backend.storage.base import DatabaseHealth
from backend.storage.oracle import tables as T
from backend.storage.oracle.connection import get_connection


class OracleHealth(DatabaseHealth):
    def counts(self) -> dict:
        with get_connection() as conn:
            with conn.cursor() as cur:
                cur.execute(f"SELECT COUNT(*) FROM {T.DOCUMENTS}")
                documents = cur.fetchone()[0]
                cur.execute(f"SELECT COUNT(*) FROM {T.CHUNKS}")
                chunks = cur.fetchone()[0]
        return {"documents": documents, "chunks": chunks}
