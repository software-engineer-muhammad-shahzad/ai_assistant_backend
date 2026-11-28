"""Oracle 26ai implementation of the storage interfaces (backend/storage/base.py).

Oracle features used here (and their PostgreSQL equivalents: docs/postgres_migration.md):
  VECTOR(1024) + VECTOR_DISTANCE(... COSINE), Oracle Text CONTAINS / SCORE, identity columns,
  RETURNING ... INTO, CLOB, JSON_VALUE / IS JSON, FETCH FIRST / OFFSET ... FETCH, SYSTIMESTAMP,
  bind variables :name.
"""
from backend.storage.base import Storage


def build_storage() -> Storage:
    from backend.storage.oracle.audit import OracleAuditStore
    from backend.storage.oracle.chats import OracleChatStore
    from backend.storage.oracle.chunks import OracleChunkSearch
    from backend.storage.oracle.departments import OracleDepartmentStore
    from backend.storage.oracle.documents import OracleDocumentStore
    from backend.storage.oracle.health import OracleHealth
    from backend.storage.oracle.monitor import OracleStorageMonitor
    from backend.storage.oracle.permissions import OraclePermissionStore
    from backend.storage.oracle.users import OracleUserStore

    return Storage(
        documents=OracleDocumentStore(),
        chunks=OracleChunkSearch(),
        users=OracleUserStore(),
        departments=OracleDepartmentStore(),
        permissions=OraclePermissionStore(),
        audit=OracleAuditStore(),
        chats=OracleChatStore(),
        health=OracleHealth(),
        monitor=OracleStorageMonitor(),
    )
