"""The separate evaluation database (EVAL_PG_DATABASE, default safety_eval) on the same PostgreSQL service.

Why a separate database on the normal service (and not a second server): on the air-gapped server PostgreSQL is one
service; a database inside it needs no extra process, port or install, and the evaluation can never share a table with
the chatbot. Only creating it needs the PostgreSQL administrator (the vector extension is not "trusted"); that is asked
once, the same way as `python -m backend.ops.backup --restore` (PG_ADMIN_USER, password from EVAL_PG_ADMIN_PASSWORD or typed).
Resetting afterwards needs only the application account (safety_app): it drops and re-creates the 8 tables.

Isolation, in three layers:
  1. activate() refuses an evaluation database that has the name of the real one, and points the application's own
     settings at the evaluation database before anything connects.
  2. A guard on psycopg refuses EVERY connection that is not to the evaluation database (or, for the one-time creation,
     to the "postgres" database as the administrator).
  3. The tables are only read and written through the application's storage layer, which uses those settings.
"""
from __future__ import annotations

import getpass
import os
from pathlib import Path

from backend.eval import config

TABLES = ("login_sessions", "user_permissions", "example_questions", "example_removed", "audit_log", "chat_messages", "chat_sessions", "document_chunks", "documents",
          "app_users", "departments")
SQL_DIR = Path(config.BACKEND_DIR) / "sql" / "postgres"
REFUSAL = "REFUSED by the evaluation: it may only use its own database"
_admin_allowed = False


class EvalDatabaseError(RuntimeError):
    pass


def check_name(name: str, real: str | None = None) -> None:
    """Raise unless `name` is a safe name for the evaluation database."""
    real = config.REAL_DATABASE if real is None else real
    if not name or name.lower() == real.lower():
        raise EvalDatabaseError(f"EVAL_PG_DATABASE ('{name}') must not be the chatbot's real database ('{real}').")
    if "eval" not in name.lower():
        raise EvalDatabaseError(f"EVAL_PG_DATABASE ('{name}') must contain 'eval' in its name, so it cannot be mistaken for real data.")


def allowed_connection(dbname: str, user: str, eval_db: str, admin_user: str, admin_ok: bool) -> bool:
    """The rule of the guard (pure, tested): the evaluation database, or 'postgres' as the administrator while creating it."""
    if dbname == eval_db:
        return True
    return admin_ok and dbname == "postgres" and user == admin_user


def _install_guard() -> None:
    import psycopg
    from psycopg.conninfo import conninfo_to_dict

    if getattr(psycopg, "_eval_guard_installed", False):
        return
    original = psycopg.Connection.connect.__func__

    def guarded(cls, conninfo: str = "", **kwargs):
        target = {**conninfo_to_dict(conninfo or ""), **{k: v for k, v in kwargs.items() if v is not None}}
        if not allowed_connection(str(target.get("dbname") or ""), str(target.get("user") or ""), config.EVAL_DATABASE,
                                  config.settings.pg_admin_user, _admin_allowed):
            raise EvalDatabaseError(f"{REFUSAL} (database '{target.get('dbname')}')")
        return original(cls, conninfo, **kwargs)

    psycopg.Connection.connect = classmethod(guarded)
    psycopg.connect = psycopg.Connection.connect
    psycopg._eval_guard_installed = True


def activate() -> None:
    """Point the application at the evaluation database. Call before anything connects."""
    check_name(config.EVAL_DATABASE)
    _install_guard()
    config.settings.pg_database = config.EVAL_DATABASE
    os.environ["PG_DATABASE"] = config.EVAL_DATABASE
    from backend.storage.postgres.connection import close_pool
    close_pool()


def _connect(user: str, password: str, database: str):
    import psycopg
    return psycopg.connect(host=config.settings.pg_host, port=config.settings.pg_port, dbname=database, user=user,
                           password=password or None, connect_timeout=10, autocommit=True)


def exists() -> bool:
    try:
        with _connect(config.settings.pg_user, config.settings.pg_password, config.EVAL_DATABASE) as conn:
            return conn.execute("SELECT 1 FROM pg_extension WHERE extname = 'vector'").fetchone() is not None
    except EvalDatabaseError:
        raise
    except Exception:
        return False


def _create_as_admin() -> None:
    """One time: CREATE DATABASE + the vector extension, as the PostgreSQL administrator."""
    global _admin_allowed
    from psycopg import sql
    from backend.ops.restore import create_statement

    admin_user = config.settings.pg_admin_user
    password = os.environ.get("EVAL_PG_ADMIN_PASSWORD") or ""
    if not password:
        if not os.isatty(0):
            raise EvalDatabaseError(f"The evaluation database '{config.EVAL_DATABASE}' does not exist yet. Set EVAL_PG_ADMIN_PASSWORD "
                                    f"(the password of {admin_user}) or run this in a terminal to be asked.")
        password = getpass.getpass(f"Password of the PostgreSQL administrator '{admin_user}' (to create '{config.EVAL_DATABASE}' once): ")
    _admin_allowed = True
    try:
        with _connect(admin_user, password, "postgres") as admin:
            # same encoding / locale as the real database (catalog information only; no chatbot data is read)
            from backend.ops.backup import BackupError
            from backend.ops.restore import read_locale
            try:
                locale = read_locale(admin, config.REAL_DATABASE)
            except BackupError:          # no database to copy from (a fresh server): a Unicode-aware ICU locale
                locale = None
            if locale is None:
                admin.execute(sql.SQL("CREATE DATABASE {} OWNER {} TEMPLATE template0 ENCODING 'UTF8' LOCALE_PROVIDER icu ICU_LOCALE 'en-US'")
                              .format(sql.Identifier(config.EVAL_DATABASE), sql.Identifier(config.settings.pg_user)))
            else:
                admin.execute(create_statement(config.EVAL_DATABASE, config.settings.pg_user, locale))
        _admin_allowed = False
        with _connect(admin_user, password, config.EVAL_DATABASE) as admin:
            admin.execute("CREATE EXTENSION IF NOT EXISTS vector")
    finally:
        _admin_allowed = False


def reset_schema() -> None:
    """Drop and re-create the 8 tables (as the application account) and run the real schema scripts."""
    with _connect(config.settings.pg_user, config.settings.pg_password, config.EVAL_DATABASE) as conn:
        conn.execute("DROP TABLE IF EXISTS eval_meta")
        for table in TABLES:
            conn.execute(f"DROP TABLE IF EXISTS public.{table} CASCADE")
        for script in sorted(SQL_DIR.glob("[01][0-9]_*.sql")):
            conn.execute(script.read_text(encoding="utf-8"))
        conn.execute("CREATE TABLE eval_meta (key text PRIMARY KEY, value text NOT NULL)")


def ensure_database() -> bool:
    """Make sure the evaluation database exists. Returns True when it had to be created."""
    if exists():
        return False
    _create_as_admin()
    return True


def get_meta(key: str) -> str | None:
    try:
        with _connect(config.settings.pg_user, config.settings.pg_password, config.EVAL_DATABASE) as conn:
            row = conn.execute("SELECT value FROM eval_meta WHERE key = %s", (key,)).fetchone()
        return row[0] if row else None
    except Exception:
        return None


def set_meta(key: str, value: str) -> None:
    with _connect(config.settings.pg_user, config.settings.pg_password, config.EVAL_DATABASE) as conn:
        conn.execute("INSERT INTO eval_meta (key, value) VALUES (%s, %s) ON CONFLICT (key) DO UPDATE SET value = EXCLUDED.value",
                     (key, value))


def ready_documents() -> int:
    try:
        with _connect(config.settings.pg_user, config.settings.pg_password, config.EVAL_DATABASE) as conn:
            return conn.execute("SELECT count(*) FROM documents WHERE status = 'READY'").fetchone()[0]
    except Exception:
        return 0
