"""Storage layer: the chatbot's own database (documents, chunks, vector + keyword search, users,
departments, permissions, audit log, chat history) behind one interface.

    from backend.storage import storage
    storage().documents.get(doc_id)
    storage().chunks.vector_search(vector, 20, "e1001")

Layout:
    base.py       the interfaces (DocumentStore, ChunkSearch, UserStore, DepartmentStore,
                  PermissionStore, AuditStore, ChatStore, DatabaseHealth, StorageMonitor)
    errors.py     DuplicateUser, DuplicateDepartment, StorageFull
    keywords.py   the words of a question for the keyword search (no SQL)
    postgres/     the PostgreSQL + pgvector implementation: ALL the SQL of the chatbot lives here
"""
from __future__ import annotations

import threading

from backend.storage.base import Storage

_storage: Storage | None = None
_lock = threading.Lock()


def _build() -> Storage:
    from backend.storage.postgres import build_storage
    return build_storage()


def storage() -> Storage:
    """The storage of the application (created on first use)."""
    global _storage
    if _storage is None:
        with _lock:
            if _storage is None:
                _storage = _build()
    return _storage
