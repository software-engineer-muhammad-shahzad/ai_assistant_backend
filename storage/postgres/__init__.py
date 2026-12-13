"""PostgreSQL + pgvector implementation of the storage interfaces (backend/storage/base.py).

Every store of the interface is implemented: documents and chunks (vector + keyword search), users, departments,
permissions, the audit log (details as jsonb), chat history (sources / follow-ups / selection as jsonb), the health check and
the storage monitor (database size, tables, free disk space).

PostgreSQL features used here:
  vector(1024) + `<=>` (cosine distance) with an HNSW index, a generated tsvector + GIN index with websearch_to_tsquery /
  ts_rank_cd, identity columns, RETURNING, `= ANY(array)`, OFFSET ... FETCH, now(), named parameters %(name)s.
"""
from backend.storage.base import Storage


def build_storage() -> Storage:
    from backend.storage.postgres.audit import PostgresAuditStore
    from backend.storage.postgres.chats import PostgresChatStore
    from backend.storage.postgres.chunks import PostgresChunkSearch
    from backend.storage.postgres.departments import PostgresDepartmentStore
    from backend.storage.postgres.documents import PostgresDocumentStore
    from backend.storage.postgres.examples import PostgresExampleStore
    from backend.storage.postgres.feedback import PostgresFeedbackStore
    from backend.storage.postgres.health import PostgresHealth
    from backend.storage.postgres.monitor import PostgresStorageMonitor
    from backend.storage.postgres.permissions import PostgresPermissionStore
    from backend.storage.postgres.sessions import PostgresSessionStore
    from backend.storage.postgres.users import PostgresUserStore

    return Storage(
        documents=PostgresDocumentStore(),
        chunks=PostgresChunkSearch(),
        users=PostgresUserStore(),
        sessions=PostgresSessionStore(),
        departments=PostgresDepartmentStore(),
        permissions=PostgresPermissionStore(),
        audit=PostgresAuditStore(),
        chats=PostgresChatStore(),
        health=PostgresHealth(),
        monitor=PostgresStorageMonitor(),
        examples=PostgresExampleStore(),
        feedback=PostgresFeedbackStore(),
    )
