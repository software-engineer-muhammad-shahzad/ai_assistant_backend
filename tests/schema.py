"""The scratch database schema of the tests: the same tables as the real database, with the prefix pt_.

The test suite never touches the real tables. It creates pt_* tables when it starts and drops them when it
ends (and at the start, in case an earlier run was killed). Only names that start with PT_ are ever dropped.

* users / departments / permissions / audit: created from backend/sql/05_users_reset.sql (so the tests follow the
  real script), with every name prefixed.
* documents / chunks / the Oracle Text index: written out here (they mirror the live tables and
  backend/sql/03_text_index.sql).
"""
from __future__ import annotations

import re
from pathlib import Path

PREFIX = "pt_"
SQL_DIR = Path(__file__).resolve().parents[1] / "sql"
USER_TABLE_NAMES = ("app_users", "departments", "user_permissions", "audit_log")
CHAT_TABLE_NAMES = ("chat_sessions", "chat_messages")
LEXER = "pt_lexer"

DOCUMENT_DDL = [
    """CREATE TABLE pt_documents (
        doc_id        NUMBER GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
        file_name     VARCHAR2(500)  NOT NULL,
        file_path     VARCHAR2(1000) NOT NULL,
        file_type     VARCHAR2(20),
        file_hash     VARCHAR2(64)   NOT NULL,
        source_type   VARCHAR2(20)   DEFAULT 'KNOWLEDGE' NOT NULL,
        owner_user    VARCHAR2(100),
        status        VARCHAR2(20)   DEFAULT 'PENDING' NOT NULL,
        error_message VARCHAR2(4000),
        page_count    NUMBER,
        chunk_count   NUMBER,
        uploaded_at   TIMESTAMP(6)   DEFAULT SYSTIMESTAMP NOT NULL,
        indexed_at    TIMESTAMP(6),
        expires_at    TIMESTAMP(6),
        CONSTRAINT pt_ck_docs_source CHECK (source_type IN ('KNOWLEDGE', 'USER_UPLOAD')),
        CONSTRAINT pt_ck_docs_status CHECK (status IN ('PENDING', 'PROCESSING', 'READY', 'FAILED', 'ARCHIVED'))
    )""",
    """CREATE TABLE pt_document_chunks (
        chunk_id    NUMBER GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
        doc_id      NUMBER NOT NULL,
        chunk_index NUMBER NOT NULL,
        page_number NUMBER,
        chunk_text  CLOB NOT NULL,
        embedding   VECTOR(1024, FLOAT32) NOT NULL,
        created_at  TIMESTAMP(6) DEFAULT SYSTIMESTAMP,
        CONSTRAINT pt_fk_chunks_doc FOREIGN KEY (doc_id) REFERENCES pt_documents (doc_id) ON DELETE CASCADE
    )""",
    "CREATE INDEX pt_idx_chunks_doc ON pt_document_chunks (doc_id)",
    "CREATE INDEX pt_idx_docs_hash ON pt_documents (file_hash)",
    "CREATE INDEX pt_idx_docs_source ON pt_documents (source_type, owner_user)",
]
LEXER_BLOCK = f"BEGIN CTX_DDL.CREATE_PREFERENCE('{LEXER}', 'WORLD_LEXER'); END;"
TEXT_INDEX = ("CREATE INDEX pt_idx_chunks_text ON pt_document_chunks (chunk_text) "
              f"INDEXTYPE IS CTXSYS.CONTEXT PARAMETERS ('LEXER {LEXER} SYNC (ON COMMIT)')")


def user_table_statements() -> list[str]:
    """The CREATE statements of 05_users_reset.sql and 07_chat_history.sql, with every table / constraint /
    index name prefixed."""
    return _statements("05_users_reset.sql") + _statements("07_chat_history.sql") + _statements("08_chat_scopes.sql") + _statements("10_chat_sources.sql")


def _statements(script: str, extra_names: tuple = ()) -> list[str]:
    text = (SQL_DIR / script).read_text(encoding="utf-8")
    lines = [l for l in text.splitlines() if not l.startswith(("PROMPT", "--"))]
    body = "\n".join(lines)
    body = body[min(i for i in (body.find("CREATE TABLE"), body.find("ALTER TABLE")) if i >= 0):]
    names = "|".join(USER_TABLE_NAMES + CHAT_TABLE_NAMES + extra_names)
    body = re.sub(rf"\b({names})\b", PREFIX + r"\1", body)
    body = re.sub(r"\b(uq|ck|fk|idx)_", PREFIX + r"\1_", body)
    statements = [s.strip() for s in body.split(";")]
    return [s for s in statements if s.upper().startswith(("CREATE", "ALTER"))]


def scratch_table_names() -> list[str]:
    return [PREFIX + n for n in USER_TABLE_NAMES + CHAT_TABLE_NAMES] + ["pt_documents", "pt_document_chunks"]


def drop_scratch_schema(conn) -> None:
    """Drop every PT_ table (and the PT_LEXER preference). Never touches any other name."""
    cur = conn.cursor()
    cur.execute("SELECT table_name FROM user_tables WHERE table_name LIKE 'PT!_%' ESCAPE '!'")
    for (name,) in cur.fetchall():
        assert name.startswith("PT_"), name
        cur.execute(f"DROP TABLE {name} CASCADE CONSTRAINTS PURGE")
    try:
        cur.execute(f"BEGIN CTX_DDL.DROP_PREFERENCE('{LEXER}'); END;")
    except Exception:
        pass                                    # no such preference
    conn.commit()


def create_scratch_schema(conn) -> None:
    drop_scratch_schema(conn)
    cur = conn.cursor()
    for statement in user_table_statements() + DOCUMENT_DDL + _statements("08_chat_attachments.sql", ("documents",)):
        cur.execute(statement)
    cur.execute(LEXER_BLOCK)
    cur.execute(TEXT_INDEX)
    conn.commit()


def clear_scratch_rows(conn) -> None:
    """Empty every scratch table (children first). Used before each test."""
    cur = conn.cursor()
    for table in ("pt_chat_messages", "pt_chat_sessions", "pt_document_chunks", "pt_documents", "pt_user_permissions", "pt_audit_log",
                  "pt_app_users", "pt_departments"):
        cur.execute(f"DELETE FROM {table}")
    conn.commit()
