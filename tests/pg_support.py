"""Helpers for the PostgreSQL storage tests: a throwaway database on the throwaway test server (see pg_test_server.py)."""
from __future__ import annotations

import os
from pathlib import Path

SQL_DIR = Path(__file__).resolve().parents[1] / "sql" / "postgres"
HOST = "127.0.0.1"
DATABASE = "test_safety_ai"
TABLES = ("answer_feedback", "login_sessions", "user_permissions", "example_questions", "example_removed", "audit_log", "chat_messages", "chat_sessions", "document_chunks", "documents",
          "app_users", "departments")


def test_port() -> int | None:
    value = os.environ.get("PG_TEST_PORT")
    return int(value) if value else None


def connect(port: int, database: str, user: str):
    import psycopg
    return psycopg.connect(host=HOST, port=port, dbname=database, user=user, connect_timeout=10, autocommit=True,
                           options="-c timezone=UTC")  # like the application: naive times are UTC


def create_test_database(port: int) -> None:
    """Drop and create `test_safety_ai` (owner safety_app, ICU locale, vector extension) and run the 7 real scripts as
    safety_app. Only ever touches the throwaway server and a database whose name starts with test_."""
    assert DATABASE.startswith("test_")
    with connect(port, "postgres", "postgres") as admin:
        admin.execute("DO $$ BEGIN IF NOT EXISTS (SELECT 1 FROM pg_roles WHERE rolname = 'safety_app') "
                      "THEN CREATE ROLE safety_app LOGIN; END IF; END $$")
        admin.execute(f"DROP DATABASE IF EXISTS {DATABASE} WITH (FORCE)")
        admin.execute(f"CREATE DATABASE {DATABASE} OWNER safety_app TEMPLATE template0 ENCODING 'UTF8' "
                      "LOCALE_PROVIDER icu ICU_LOCALE 'en-US'")
    with connect(port, DATABASE, "postgres") as admin:
        admin.execute("CREATE EXTENSION IF NOT EXISTS vector")
    with connect(port, DATABASE, "safety_app") as app:
        for script in sorted(SQL_DIR.glob("[01][0-9]_*.sql")):
            app.execute(script.read_text(encoding="utf-8"))


def drop_test_database(port: int) -> None:
    assert DATABASE.startswith("test_")
    with connect(port, "postgres", "postgres") as admin:
        admin.execute(f"DROP DATABASE IF EXISTS {DATABASE} WITH (FORCE)")
