"""The Oracle 26ai connection pool of the chatbot's own database (ORACLE_USER / ORACLE_PASSWORD / ORACLE_DSN).

Used only by this storage backend. The Oracle 12c read-only connection is separate: it never goes
through here and does not use these settings.
"""
import oracledb

from backend.core.config import settings

# Read CLOB columns (such as chunk_text) as normal Python strings.
oracledb.defaults.fetch_lobs = False

_pool: oracledb.ConnectionPool | None = None


def _get_pool() -> oracledb.ConnectionPool:
    global _pool
    if _pool is None:
        _pool = oracledb.create_pool(
            user=settings.oracle_user,
            password=settings.oracle_password,
            dsn=settings.oracle_dsn,
            min=1,
            max=4,
            increment=1,
        )
    return _pool


def get_connection() -> oracledb.Connection:
    return _get_pool().acquire()
