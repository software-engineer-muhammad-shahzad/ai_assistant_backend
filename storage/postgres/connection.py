"""The PostgreSQL connection pool of the chatbot's own database (PG_HOST / PG_PORT / PG_DATABASE / PG_USER / PG_PASSWORD).

* The pool is opened LAZILY, on the first use, and this module imports psycopg only then: in Oracle mode (DB_BACKEND=oracle)
  psycopg is never needed.
* Every connection gets pgvector registered (a vector column can be sent and read), the session time zone UTC, and a loader
  that returns `timestamptz` values as NAIVE UTC datetimes (what the rest of the application uses everywhere).
* transaction() is the only way to get a connection: it commits when the block ends well and rolls back when it raises.
* The password is only passed to psycopg as a parameter. It is never put in a string that could be printed or logged.
"""
from __future__ import annotations

import threading
from contextlib import contextmanager
from datetime import timezone

from backend.core.config import settings

POOL_TIMEOUT_SECONDS = 15      # how long a request waits for a free connection

_pool = None
_lock = threading.Lock()


def _configure(conn) -> None:
    """Runs once for every new connection of the pool."""
    from pgvector.psycopg import register_vector
    from psycopg.types.datetime import TimestamptzLoader

    class NaiveUtcTimestamptz(TimestamptzLoader):
        def load(self, data):
            value = super().load(data)
            return value.astimezone(timezone.utc).replace(tzinfo=None) if value.tzinfo else value

    register_vector(conn)
    conn.adapters.register_loader("timestamptz", NaiveUtcTimestamptz)
    conn.commit()              # the pool wants the connection idle (not inside a transaction)


def _get_pool():
    global _pool
    if _pool is None:
        with _lock:
            if _pool is None:
                from psycopg_pool import ConnectionPool

                pool = ConnectionPool(
                    conninfo="",
                    kwargs={"host": settings.pg_host, "port": settings.pg_port, "dbname": settings.pg_database,
                            "user": settings.pg_user, "password": settings.pg_password or None,
                            "options": "-c timezone=UTC", "connect_timeout": 10},
                    min_size=settings.pg_pool_min, max_size=settings.pg_pool_max,
                    configure=_configure, open=False, name="safety-postgres", timeout=POOL_TIMEOUT_SECONDS)
                pool.open(wait=True, timeout=POOL_TIMEOUT_SECONDS)
                _pool = pool
    return _pool


@contextmanager
def transaction():
    """A connection from the pool for one unit of work: committed at the end, rolled back on an error."""
    with _get_pool().connection() as conn:
        try:
            yield conn
            conn.commit()
        except BaseException:
            conn.rollback()
            raise


def close_pool() -> None:
    """Close the pool (used by tests that change the PG_* settings)."""
    global _pool
    with _lock:
        if _pool is not None:
            _pool.close()
            _pool = None
