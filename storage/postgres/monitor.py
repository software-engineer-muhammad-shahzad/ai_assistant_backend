"""PostgreSQL: how much space the chatbot's data uses, and how much disk is left.

PostgreSQL has no 12 GB limit (that is Oracle Free), so what matters is the disk that holds the data directory:
  * pg_database_size of the database, the tables (chunks and their vectors first) and the vector / keyword indexes,
  * the free and total space of the disk that holds the PostgreSQL data directory.
The data directory is asked from the server (SHOW data_directory: needs a role allowed to read settings); if that is not
allowed, set PG_DATA_DIR in backend/.env. The disk is only measured when PostgreSQL runs on this computer (the backend can
only look at its own disks). No row is lost: the numbers are only read.
"""
from __future__ import annotations

import shutil
from pathlib import Path

from backend.core.config import settings
from backend.storage.base import StorageMonitor
from backend.storage.postgres.connection import transaction

LOCAL_HOSTS = ("localhost", "127.0.0.1", "::1")


def data_directory(conn) -> tuple[str | None, str]:
    """(the folder, where it came from). The server's own answer first, then PG_DATA_DIR."""
    try:
        return conn.execute("SELECT current_setting('data_directory')").fetchone()[0], "server"
    except Exception:
        conn.rollback()                      # a refused setting must not break the rest of the report
    return (settings.pg_data_dir or None), ("PG_DATA_DIR" if settings.pg_data_dir else "unknown")


def disk_report(path: str | None, source: str) -> dict | None:
    """Free and total space of the disk that holds `path`, or None with the reason."""
    if settings.pg_host.lower() not in LOCAL_HOSTS:
        return {"available": False, "note": "PostgreSQL runs on another computer: its disk cannot be measured from here."}
    if not path:
        return {"available": False, "note": "The data directory is unknown: set PG_DATA_DIR in backend/.env."}
    try:
        total, used, free = shutil.disk_usage(Path(path))
    except OSError:
        return {"available": False, "path": path, "note": "The disk of the data directory cannot be read from here."}
    return {"available": True, "path": path, "source": source, "total_bytes": int(total), "used_bytes": int(used),
            "free_bytes": int(free), "free_percent": round(free / total * 100, 2) if total else 0.0}


class PostgresStorageMonitor(StorageMonitor):
    def usage(self) -> dict:
        with transaction() as conn:
            database_bytes = int(conn.execute("SELECT pg_database_size(current_database())").fetchone()[0])
            tables = {name: int(size) for name, size in conn.execute(
                "SELECT c.relname, pg_total_relation_size(c.oid) FROM pg_class c JOIN pg_namespace n ON n.oid = c.relnamespace "
                "WHERE c.relkind = 'r' AND n.nspname = 'public'").fetchall()}
            chunk_table, embedding_index, text_index, chunk_indexes = conn.execute(
                "SELECT pg_table_size('document_chunks'), "
                "COALESCE((SELECT pg_relation_size(to_regclass('idx_chunks_embedding'))), 0), "
                "COALESCE((SELECT pg_relation_size(to_regclass('idx_chunks_tsv'))), 0), pg_indexes_size('document_chunks')").fetchone()
            chunk_count = int(conn.execute("SELECT COUNT(*) FROM document_chunks").fetchone()[0])
            pages, chunks = conn.execute("SELECT COALESCE(SUM(page_count), 0), COALESCE(SUM(chunk_count), 0) FROM documents "
                                         "WHERE status = 'READY'").fetchone()
            path, source = data_directory(conn)
        text_index, embedding_index, chunk_table, chunk_indexes = int(text_index), int(embedding_index), int(chunk_table), int(chunk_indexes)

        breakdown = {
            "DOCUMENTS": tables.get("documents", 0),
            "DOCUMENT_CHUNKS": chunk_table + chunk_indexes - text_index,     # the text and the vectors, with their indexes
            "TEXT_INDEX": text_index,                                        # the keyword-search index (GIN)
            "AUDIT_LOG": tables.get("audit_log", 0),
            "CHAT_HISTORY": tables.get("chat_sessions", 0) + tables.get("chat_messages", 0),
        }
        breakdown["OTHER"] = max(database_bytes - sum(breakdown.values()), 0)         # users, permissions and PostgreSQL's own catalogs
        small = ("app_users", "departments", "user_permissions")
        largest = sorted(({"name": n, "bytes": s} for n, s in tables.items()), key=lambda t: (t["name"] != "document_chunks", -t["bytes"]))
        return {
            "backend": "postgres",
            "used_bytes": database_bytes,
            "breakdown": breakdown,
            "other_tables": sorted(({"name": n, "bytes": tables.get(n, 0)} for n in small), key=lambda t: -t["bytes"]),
            "largest_tables": largest,                                         # document_chunks (text + vectors) always first
            "chunk_detail": {"table_bytes": chunk_table, "embedding_index_bytes": embedding_index,
                             "text_index_bytes": text_index, "other_index_bytes": max(chunk_indexes - embedding_index - text_index, 0)},
            "chunk_count": chunk_count,
            "ready_pages": int(pages),
            "ready_chunks": int(chunks),
            "disk": disk_report(path, source),
        }
