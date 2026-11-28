"""The read-only migration check (Oracle -> PostgreSQL). The Oracle side reads the scratch tables pt_*; the tests that
also need PostgreSQL use the throwaway server and are skipped without PG_TEST_PORT."""
from __future__ import annotations

import json

import pytest

from backend.storage import migrate_oracle_to_postgres as migrate
from backend.storage.oracle.connection import get_connection

QUESTION = "near miss corrective action"
NEAR_MISS = "A near miss is an unplanned event that did not cause injury. The corrective action must be recorded. " * 3
PT_TABLES = {"departments": "pt_departments", "app_users": "pt_app_users", "user_permissions": "pt_user_permissions",
             "audit_log": "pt_audit_log", "documents": "pt_documents", "document_chunks": "pt_document_chunks",
             "chat_sessions": "pt_chat_sessions", "chat_messages": "pt_chat_messages"}


def oracle_only() -> migrate.Report:
    report = migrate.Report()
    migrate.check_oracle(report)
    return report


def oracle_rows(db) -> dict:
    return {name: db.count(table) for name, table in PT_TABLES.items()}


def pg_rows(pg) -> dict:
    return {name: pg.sql(f"SELECT COUNT(*) FROM {name}")[0][0] for name in PT_TABLES}


@pytest.fixture
def some_data(admin_client, user_client, index_text, inline_worker, fake_llm):
    """Users, an upload (with its audit event), an indexed document, a chat with two messages."""
    index_text("near_miss.txt", NEAR_MISS)
    r = admin_client.post("/api/documents/upload", files=[("files", ("rules.txt", (NEAR_MISS + " قواعد").encode(), "text/plain"))])
    assert r.status_code == 200, r.text
    fake_llm.say("Record the corrective action.\n<followups>\nWho signed it?\n</followups>")
    r = user_client.post("/api/chat", json={"message": QUESTION})
    assert r.status_code == 200, r.text
    assert any(json.loads(line)["type"] == "session" for line in r.text.splitlines() if line.strip())


# ------------------------------------------------------------------ Oracle side

def test_counts_and_highest_ids_are_correct(some_data, db):
    report = oracle_only()
    assert report.facts["oracle_counts"] == oracle_rows(db)
    assert report.facts["oracle_counts"]["documents"] == 2 and report.facts["oracle_counts"]["chat_messages"] == 2
    assert report.facts["oracle_counts"]["audit_log"] >= 3
    connection = get_connection()
    try:
        cur = connection.cursor()
        cur.execute("SELECT MAX(chunk_id) FROM pt_document_chunks")
        assert report.facts["oracle_max_ids"]["document_chunks"] == cur.fetchone()[0]
    finally:
        connection.close()
    assert report.blockers == []
    assert report.facts["nul"] == {} and report.facts["json_invalid"] == {} and report.facts["wrong_embeddings"] == 0
    assert set(report.facts["orphans"].values()) == {0}


def test_the_upload_time_is_compared_with_the_audit_log(some_data):
    report = oracle_only()
    differences = report.facts["upload_differences_hours"]
    assert len(differences) == 1                                   # only rules.txt was uploaded through the application
    assert abs(differences[0] - report.facts["server_offset_hours"]) < 0.1
    assert "DOC_UPLOAD/DOCUMENT" in report.text()


def test_a_nul_character_is_counted(index_text, db):
    index_text("near_miss.txt", NEAR_MISS)
    db.execute("UPDATE pt_document_chunks SET chunk_text = chunk_text || CHR(0)")
    report = oracle_only()
    assert report.facts["nul"] == {"document_chunks.chunk_text": db.count("pt_document_chunks")}
    assert any("document_chunks.chunk_text" in what and "NUL" in what for what, _ in report.warnings)


def test_json_that_jsonb_would_refuse_is_counted(make_user, db):
    make_user("e1001")
    db.execute("INSERT INTO pt_audit_log (event_time, action, success, details) VALUES "
               "(SYSTIMESTAMP, 'TEST', 1, :d)", {"d": json.dumps({"reason": "a\x00b"})})
    report = oracle_only()
    assert report.facts["json_nul"] == {"audit_log.details": 1} and report.facts["json_invalid"] == {}


def test_an_orphan_row_is_reported(db):
    """The scratch schema has the foreign key, so it is switched off for the one orphan row and switched on again."""
    connection = get_connection()
    try:
        cur = connection.cursor()
        cur.execute("SELECT constraint_name FROM user_constraints WHERE table_name = 'PT_CHAT_MESSAGES' "
                    "AND constraint_type = 'R'")
        names = [row[0] for row in cur.fetchall()]
    finally:
        connection.close()
    if not names:
        pytest.skip("pt_chat_messages has no foreign key to switch off")
    try:
        for name in names:
            db.execute(f"ALTER TABLE pt_chat_messages DISABLE CONSTRAINT {name}")
        db.execute("INSERT INTO pt_chat_messages (session_id, role, content) VALUES (987654, 'user', 'orphan')")
        report = oracle_only()
        assert "orphans" in report.facts, report.text()
        assert report.facts["orphans"]["chat_messages.session_id"] == 1
        assert any("chat_messages.session_id" in what for what, _ in report.blockers) and not report.ready
    finally:
        db.execute("DELETE FROM pt_chat_messages WHERE session_id = 987654")
        for name in names:
            db.execute(f"ALTER TABLE pt_chat_messages ENABLE CONSTRAINT {name}")


def test_only_queries_can_be_sent():
    for statement in ("DELETE FROM pt_documents", "  update pt_documents set status = 'READY'", "TRUNCATE documents"):
        with pytest.raises(RuntimeError, match="only read"):
            migrate._query(None, statement)


def test_run_and_verify_are_not_implemented_yet(capsys):
    for command in ("run", "verify"):
        assert migrate.main([command]) == 2
        assert "not implemented yet" in capsys.readouterr().out


# ------------------------------------------------------------------ both databases (PostgreSQL test server)

def test_empty_databases_are_ready(pg, capsys):
    code = migrate.main(["check"])
    output = capsys.readouterr().out
    assert code == 0, output
    assert "READY for \"run\"" in output and "BLOCKERS: none" in output
    assert "there is no database table for it" in output


def test_both_sides_are_reported(pg, some_data):
    report = migrate.run_check()
    assert report.ready, report.text()
    assert set(report.facts["pg_counts"].values()) == {0}
    assert report.facts["urdu_words"] == 3 and report.facts["identity_wrong"] == []
    assert report.facts["pg_foreign_keys"] == len(migrate.FOREIGN_KEYS)
    assert report.facts["vector_version"]


def test_a_postgres_table_with_a_row_is_a_blocker(pg, capsys):
    pg.sql("INSERT INTO departments (name) VALUES ('Ops')")
    code = migrate.main(["check"])
    output = capsys.readouterr().out
    assert code == 1 and "NOT READY" in output
    assert "the PostgreSQL table departments already has 1 row(s)" in output and "--reset" in output


def test_an_unreachable_postgres_is_a_blocker_and_shows_no_password(monkeypatch):
    def broken():
        raise OSError("connection refused for password=Secret-123456")
    from backend.core.config import settings
    from backend.storage.postgres import connection
    monkeypatch.setattr(settings, "pg_password", "Secret-123456")
    monkeypatch.setattr(connection, "transaction", broken)
    report = migrate.Report()
    migrate.check_postgres(report)
    assert not report.ready and "Secret-123456" not in report.text() and "***" in report.text()


def test_the_check_never_writes(pg, some_data, db):
    pg.sql("INSERT INTO departments (name) VALUES ('Ops')")
    before = oracle_rows(db), pg_rows(pg)
    migrate.run_check()
    assert (oracle_rows(db), pg_rows(pg)) == before
