r"""A THROWAWAY PostgreSQL server for the test suite (never your real safety_ai database).

    python backend/tests/pg_test_server.py start      # creates the data folder on first use, starts the server on port 55432
    python backend/tests/pg_test_server.py stop
    python backend/tests/pg_test_server.py status

The tests do not need these commands: conftest.py starts the server for a run when it is not running (and stops it
again). With PG_TEST_PORT set, the server on that port must already be running.

The server listens on 127.0.0.1 only, accepts any local connection (trust) and keeps its files in
%TEMP%\safety_pg_test. The tests create their own database `test_safety_ai` there (and drop it at the end) from the real
scripts in backend/sql/postgres. PostgreSQL's bin folder: environment variable PG_BIN, default
C:\Program Files\PostgreSQL\19\bin. The pgvector extension must be installed in that PostgreSQL.
"""
from __future__ import annotations

import os
import subprocess
import sys
import tempfile
from pathlib import Path

PORT = int(os.environ.get("PG_TEST_PORT") or 55432)
BIN = Path(os.environ.get("PG_BIN") or r"C:\Program Files\PostgreSQL\19\bin")
DATA = Path(tempfile.gettempdir()) / "safety_pg_test"
LOG = Path(tempfile.gettempdir()) / "safety_pg_test.log"


def run(*args) -> int:
    return subprocess.run([str(BIN / args[0]), *map(str, args[1:])], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL).returncode


def main() -> int:
    action = sys.argv[1] if len(sys.argv) > 1 else "status"
    if action == "start":
        if not (DATA / "PG_VERSION").exists():
            code = run("initdb", "-D", DATA, "-U", "postgres", "--auth=trust", "-E", "UTF8", "--locale-provider=icu",
                       "--icu-locale=en-US", "--no-instructions")
            if code:
                print("initdb failed"); return code
        code = run("pg_ctl", "-D", DATA, "-o", f"-p {PORT} -c listen_addresses=127.0.0.1", "-l", LOG, "-w", "start")
        print(f"test server on 127.0.0.1:{PORT}" if code == 0 else f"could not start (see {LOG})")
        return code
    if action == "stop":
        return run("pg_ctl", "-D", DATA, "-m", "fast", "stop")
    print("running" if run("pg_ctl", "-D", DATA, "status") == 0 else "stopped")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
