"""Keeps the test suite away from the real databases. conftest.py calls install() before the application is imported.

  * DB_BACKEND is "postgres" for the whole test run, whatever backend/.env says (an environment variable wins over .env).
  * PostgreSQL: every connection made through psycopg (also by the application's pool) is refused, unless it goes to the
    throwaway test server: this computer, the port in PG_TEST_PORT (never the real PG_PORT or 5432) and the database
    "postgres" or one whose name starts with "test_". The real safety_ai can therefore never be reached from a test.
  * Oracle 26ai: the application's Oracle storage can only connect while a test marked oracle26ai runs (conftest sets
    oracle_allowed and points the table names at the scratch tables pt_*). Elsewhere it is refused, so no test can touch
    the real Oracle tables by accident.
"""
from __future__ import annotations

import os
from pathlib import Path

from dotenv import dotenv_values

ENV_FILE = Path(__file__).resolve().parents[1] / ".env"
LOCAL_HOSTS = ("127.0.0.1", "localhost")
REFUSAL = "REFUSED by the test suite: tests must never connect to the real PostgreSQL"
ORACLE_REFUSAL = "REFUSED by the test suite: only a test marked oracle26ai may use Oracle 26ai (scratch tables pt_*)"
oracle_allowed = False                  # True only inside the fixtures of the oracle26ai tests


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
               and (database == "postgres" or database.startswith("test_")))
    if not allowed:
        raise RealDatabaseRefused(f"{REFUSAL} (host '{host}', port '{port}', database '{database}'; "
                                  f"allowed: the test server in PG_TEST_PORT and a test_ database)")


def _guard_oracle() -> None:
    """Refuse the application's Oracle pool outside the oracle26ai tests. (Needs the application to be importable.)"""
    from backend.storage.oracle import connection

    original = connection._get_pool

    def guarded():
        if not oracle_allowed:
            raise RealDatabaseRefused(ORACLE_REFUSAL)
        return original()

    connection._get_pool = guarded


def install() -> None:
    os.environ["DB_BACKEND"] = "postgres"
    if not getattr(install, "oracle_guarded", False):
        _guard_oracle()
        install.oracle_guarded = True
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
