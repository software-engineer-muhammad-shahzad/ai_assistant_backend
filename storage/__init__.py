"""Storage layer: the chatbot's own database (documents, chunks, vector + keyword search, users,
departments, permissions, audit log) behind one interface.

    from backend.storage import storage
    storage().documents.get(doc_id)
    storage().chunks.vector_search(vector, 20, "e1001")

Layout:
    base.py       the interfaces (DocumentStore, ChunkSearch, UserStore, DepartmentStore,
                  PermissionStore, AuditStore, DatabaseHealth)
    errors.py     DuplicateUser, DuplicateDepartment
    keywords.py   the words of a question for the keyword search (no SQL)
    oracle/       the Oracle 26ai implementation: ALL the SQL of the chatbot lives here

DB_BACKEND (backend/.env) chooses the implementation. Only "oracle" exists today; see
docs/postgres_migration.md for the PostgreSQL + pgvector plan.
"""
from __future__ import annotations

import threading

from backend.core.config import settings
from backend.storage.base import Storage

_storage: Storage | None = None
_lock = threading.Lock()


def _build(backend: str) -> Storage:
    if backend == "oracle":
        from backend.storage.oracle import build_storage
        return build_storage()
    if backend == "postgres":
        from backend.storage.postgres import build_storage
        return build_storage()
    raise RuntimeError(f"DB_BACKEND '{backend}' is not supported (use oracle or postgres).")


def storage() -> Storage:
    """The storage backend chosen by DB_BACKEND (created on first use)."""
    global _storage
    if _storage is None:
        with _lock:
            if _storage is None:
                _storage = _build(settings.db_backend)
    return _storage
