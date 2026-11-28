"""PostgreSQL: database health check."""
from backend.storage.base import DatabaseHealth
from backend.storage.postgres.connection import transaction


class PostgresHealth(DatabaseHealth):
    def counts(self) -> dict:
        with transaction() as conn:
            cur = conn.cursor()
            documents = cur.execute("SELECT COUNT(*) FROM documents").fetchone()[0]
            chunks = cur.execute("SELECT COUNT(*) FROM document_chunks").fetchone()[0]
        return {"documents": int(documents), "chunks": int(chunks)}
