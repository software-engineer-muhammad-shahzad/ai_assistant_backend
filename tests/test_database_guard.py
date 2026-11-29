"""The proof that the tests stay away from the real databases (see db_guard.py)."""
from __future__ import annotations

import asyncio
import os
import subprocess
import sys
from pathlib import Path

import pytest

from conftest import ROOT

TESTS = Path(__file__).resolve().parent
# Run in a new process, as pytest would start: import conftest first, then use the application. No query is ever sent.
PROBE = r"""
import conftest, psycopg
from backend.core.config import settings
from backend.storage import storage
from backend.storage.postgres import connection

print("storage", type(storage().documents).__name__)
real = dict(host=settings.pg_host, port=settings.pg_port, dbname=settings.pg_database, user=settings.pg_user,
            password=settings.pg_password or None, connect_timeout=3)
print("real database", settings.pg_database)
attempts = {
    "the real settings": real,
    "the real database on the test port": {**real, "host": "127.0.0.1", "port": 55432},
    "a test database on the real port": {**real, "dbname": "test_safety_ai"},
}
for name, arguments in attempts.items():
    for call in (psycopg.connect, psycopg.Connection.connect):
        try:
            call(**arguments).close()
            print("CONNECTED", name)
        except conftest.db_guard.RealDatabaseRefused as exc:
            assert not settings.pg_password or settings.pg_password not in str(exc)
            print("refused", name)
connection.POOL_TIMEOUT_SECONDS = 2
try:
    with connection.transaction():
        print("CONNECTED through the pool of the application")
except Exception as exc:
    print("refused the pool of the application", type(exc).__name__)
connection.close_pool()
"""


def test_the_suite_runs_on_the_test_database_and_refuses_the_real_one():
    from backend.core.config import settings
    from backend.storage import storage

    import db_guard

    # this run: the test server and the test database
    assert type(storage().documents).__name__ == "PostgresDocumentStore"
    assert settings.pg_database == "test_safety_ai" and settings.pg_host == "127.0.0.1"
    assert settings.pg_port == int(os.environ["PG_TEST_PORT"]) and settings.pg_port not in db_guard.real_ports()

    # a new process, with a test server configured, that uses the settings of backend/.env
    environment = {**os.environ, "PG_TEST_PORT": "55432", "PYTHONIOENCODING": "utf-8",
                   "PYTHONPATH": os.pathsep.join([str(ROOT), str(TESTS)])}
    result = subprocess.run([sys.executable, "-c", PROBE], cwd=TESTS, env=environment, capture_output=True, text=True,
                            encoding="utf-8", timeout=90)
    out = result.stdout
    assert result.returncode == 0, out + result.stderr
    assert "storage PostgresDocumentStore" in out and "real database safety_ai" in out
    assert "CONNECTED" not in out, out
    assert out.count("refused the real settings") == 2 and out.count("refused the real database on the test port") == 2
    assert out.count("refused a test database on the real port") == 2 and "refused the pool of the application" in out


def test_no_test_can_open_an_oracledb_connection():
    import oracledb

    import db_guard

    where = dict(user="nobody", password="x", dsn="127.0.0.1:1/NOWHERE")
    for call in (oracledb.connect, oracledb.create_pool, oracledb.Connection, oracledb.ConnectionPool,
                 oracledb.AsyncConnection, oracledb.create_pool_async):
        with pytest.raises(db_guard.RealDatabaseRefused, match="oracledb"):
            call(**where)
    with pytest.raises(db_guard.RealDatabaseRefused, match="oracledb"):
        asyncio.run(_connect_async(oracledb, where))
    from oracledb import connect                          # a name imported later is the refusing one too
    with pytest.raises(db_guard.RealDatabaseRefused):
        connect(**where)


async def _connect_async(oracledb, where):
    await oracledb.connect_async(**where)
