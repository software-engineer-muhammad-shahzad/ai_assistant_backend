"""Keeps the test suite away from the real databases. conftest.py calls install() before the application is imported.

  * PostgreSQL: every connection made through psycopg (also by the application's pool) is refused, unless it goes to the
    throwaway test server: this computer, the port in PG_TEST_PORT (never the real PG_PORT or 5432) and the database
    "postgres", "restore_check" or one whose name starts with "test_". The real safety_ai can therefore never be reached from a test.
  * oracledb (the future Oracle 12c records database): no test can open any connection or pool, whatever the address.
"""
from __future__ import annotations

import os
from pathlib import Path

from dotenv import dotenv_values

ENV_FILE = Path(__file__).resolve().parents[1] / ".env"
LOCAL_HOSTS = ("127.0.0.1", "localhost")
SERVER_DATABASES = ("postgres", "restore_check")     # besides test_*: the backup tool's test restore (backend/ops/backup.py)
REFUSAL = "REFUSED by the test suite: tests must never connect to the real PostgreSQL"
ORACLEDB_REFUSAL = "REFUSED by the test suite: no test may open an oracledb connection"


class RealDatabaseRefused(RuntimeError):
    pass


def real_ports() -> set[int]:
    """The ports of the real PostgreSQL: the default one and PG_PORT of backend/.env."""
    ports = {5432}
    value = (dotenv_values(ENV_FILE).get("PG_PORT") or "").strip()
    if value.isdigit():
        ports.add(int(value))
    return ports


def check_target(conninfo: str = "", **kwargs) -> None:
    """Raise RealDatabaseRefused unless this connection goes to the throwaway test server. The message never holds a
    password."""
    from psycopg.conninfo import conninfo_to_dict

    wanted = {k: v for k, v in kwargs.items() if k in ("host", "hostaddr", "port", "dbname", "service")}
    target = {**conninfo_to_dict(conninfo or ""), **{k: v for k, v in wanted.items() if v is not None}}
    host, port, database = str(target.get("host") or ""), str(target.get("port") or ""), str(target.get("dbname") or "")
    test_port = (os.environ.get("PG_TEST_PORT") or "").strip()
    allowed = (test_port.isdigit() and port == test_port and int(port) not in real_ports() and host in LOCAL_HOSTS
               and not target.get("hostaddr") and not target.get("service")
               and (database in SERVER_DATABASES or database.startswith("test_")))
    if not allowed:
        raise RealDatabaseRefused(f"{REFUSAL} (host '{host}', port '{port}', database '{database}'; "
                                  f"allowed: the test server in PG_TEST_PORT and a test_ database)")


def _refuse_oracledb() -> None:
    """Every way oracledb opens a connection or a pool raises RealDatabaseRefused."""
    try:
        import oracledb
    except ImportError:                     # not installed: nothing can connect
        return

    def refused(*args, **kwargs):
        raise RealDatabaseRefused(ORACLEDB_REFUSAL)

    for name in ("Connection", "AsyncConnection", "ConnectionPool", "AsyncConnectionPool"):
        getattr(oracledb, name).__init__ = refused         # also reaches references taken before (connect, create_pool)
    for name in ("connect", "connect_async", "create_pool", "create_pool_async"):
        setattr(oracledb, name, refused)


def install() -> None:
    _refuse_oracledb()
    try:
        import psycopg
    except ImportError:                     # no PostgreSQL driver installed: nothing can connect
        return
    if getattr(psycopg, "_test_guard_installed", False):
        return
    original = psycopg.Connection.connect.__func__

    def guarded(cls, conninfo: str = "", **kwargs):
        check_target(conninfo, **kwargs)
        return original(cls, conninfo, **kwargs)

    async def refused(cls, *args, **kwargs):
        raise RealDatabaseRefused(f"{REFUSAL} (asynchronous connections are not used by the application)")

    psycopg.Connection.connect = classmethod(guarded)
    psycopg.connect = psycopg.Connection.connect
    psycopg.AsyncConnection.connect = classmethod(refused)
    psycopg._test_guard_installed = True
