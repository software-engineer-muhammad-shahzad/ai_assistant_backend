"""The "run" command of the migration: the Oracle scratch tables pt_* are copied into the throwaway PostgreSQL
(PG_TEST_PORT; skipped without it)."""
from __future__ import annotations

import json
import threading
from array import array
from datetime import timedelta
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest

from backend.core.timeutil import utcnow
from backend.storage import migrate_oracle_to_postgres as migrate
from backend.storage.oracle.connection import get_connection
from fakes import text_vector

URDU = "حادثے کی اطلاع فوری طور پر دیں"
URDU_WORD = "اطلاع"
NEAR_MISS = "A near miss is an unplanned event that did not cause injury. The corrective action must be recorded. "
SOURCES = [{"chunk_id": 1, "file_name": "near_miss.txt", "page": 1, "similarity": 0.812, "note": URDU}]
SELECTION = {"knowledge": "all", "uploads": [1, 2], "database": False}
# every sentence differs, so that no two chunks are equally similar to a query (equal ones may come in any order)
HELMETS = " ".join(f"Rule {i}: wear a helmet and safety shoes " + "near the crane " * (i % 4) + f"in area {i * 7}."
                   for i in range(40))


def run(*arguments) -> int:
    return migrate.main(["run", "--skip-app-check", *arguments])


def pg_query(sql, params=None) -> list[tuple]:
    from backend.storage.postgres.connection import transaction
    with transaction() as conn:                         # vectors and naive UTC times, as the application reads them
        return conn.execute(sql, params).fetchall()


def pg_counts() -> dict:
    return {name: pg_query(f"SELECT COUNT(*) FROM {name}")[0][0] for name in migrate.COPY_ORDER}


def oracle_rows(table: str) -> list[tuple]:
    """The rows of a scratch table, converted here (independently of the migration) to what PostgreSQL should hold."""
    columns = migrate.COPY_COLUMNS[table]
    selected = ", ".join(f"TO_CLOB({c})" if (table, c) in migrate.JSON_COLUMNS else c for c in columns)
    connection = get_connection()
    try:
        cur = connection.cursor()
        cur.execute(f"SELECT {selected} FROM pt_{table} ORDER BY {columns[0]}")
        rows = []
        for row in cur.fetchall():
            values = []
            for column, value in zip(columns, row):
                value = value.read() if hasattr(value, "read") else value
                if value is not None and f"{table}.{column}" in migrate.BOOLEAN_COLUMNS:
                    value = bool(value)
                elif value is not None and (table, column) in migrate.JSON_COLUMNS:
                    value = json.loads(value)
                elif column == "embedding":
                    value = [float(x) for x in value]
                values.append(value)
            rows.append(tuple(values))
        return rows
    finally:
        connection.close()


def copied_rows(table: str) -> list[tuple]:
    columns = migrate.COPY_COLUMNS[table]
    rows = pg_query(f"SELECT {', '.join(columns)} FROM {table} ORDER BY {columns[0]}")
    plain = lambda v: [float(x) for x in (v.to_list() if hasattr(v, "to_list") else v)]
    return [tuple(plain(v) if c == "embedding" else v for c, v in zip(columns, row)) for row in rows]


@pytest.fixture
def small_set(make_user, admin, admin_client, index_text, db):
    """Department, admin and user, a permission grant, audit rows, a chat, a knowledge document and a user upload."""
    person = make_user("e1001", department="Ops")
    r = admin_client.post(f"/api/users/{person.user.user_id}/permissions",
                          json={"valid_until": (utcnow() + timedelta(days=3)).isoformat() + "Z", "reason": URDU})
    assert r.status_code in (200, 201), r.text
    db.execute("INSERT INTO pt_departments (name, is_active) VALUES ('Closed', 0)")
    db.execute("INSERT INTO pt_audit_log (event_time, action, success, details) VALUES (SYSTIMESTAMP, 'TEST', 0, :d)",
               {"d": json.dumps({"reason": URDU, "list": [1, 2.5, None, True], "nested": {"a": "b"}}, ensure_ascii=False)})
    index_text("near_miss.txt", NEAR_MISS * 12 + "\n\n" + URDU + "\n\n" + HELMETS)
    index_text("mine.txt", "My own note about the forklift certificate. " + URDU, owner="e1001",
               expires_at=utcnow() + timedelta(days=5))
    for title, deleted in (("first chat", 0), ("deleted chat", 1)):
        db.execute("INSERT INTO pt_chat_sessions (user_id, title, is_deleted, attached_file_name, search_in) "
                   "VALUES (:u, :t, :d, 'mine.txt', :s)",
                   {"u": person.user.user_id, "t": title, "d": deleted, "s": json.dumps(SELECTION)})
    for role, content, found in (("user", URDU, None), ("assistant", "Report it at once.", 1),
                                 ("assistant", "Not found.", 0)):
        db.execute("INSERT INTO pt_chat_messages (session_id, role, content, used_sources, other_sources, followups, "
                   "answer_found, search_in, scope) SELECT MIN(session_id), :r, :c, :s, :o, :f, :a, :i, 'ALL' "
                   "FROM pt_chat_sessions",
                   {"r": role, "c": content, "s": json.dumps(SOURCES, ensure_ascii=False), "o": "[]",
                    "f": json.dumps(["Who signed it?", URDU], ensure_ascii=False), "a": found, "i": json.dumps(SELECTION)})
    return person


@pytest.mark.oracle26ai
def test_a_full_copy_keeps_every_value(pg, small_set, capsys):
    from backend.storage.oracle.chunks import OracleChunkSearch
    from backend.storage.postgres.chunks import PostgresChunkSearch

    code = run()
    output = capsys.readouterr().out
    assert code == 0 and output.strip().endswith("COMMITTED"), output
    offset = timedelta(hours=migrate.run_check().facts["server_offset_hours"])
    for table in migrate.COPY_ORDER:
        expected, actual = oracle_rows(table), copied_rows(table)
        assert expected, f"no test rows in {table}"
        assert len(actual) == len(expected), table
        for want, got in zip(expected, actual):
            for column, a, b in zip(migrate.COPY_COLUMNS[table], want, got):
                if a is not None and f"{table}.{column}" in migrate.SERVER_CLOCK_COLUMNS:
                    a = a - offset
                assert a == b and type(a) is type(b), (table, column, got[0], a if column != "embedding" else "vector")
    assert {r[0] for r in pg_query("SELECT answer_found FROM chat_messages")} == {True, False, None}

    oracle, postgres = OracleChunkSearch(), PostgresChunkSearch()
    stored = array("f", copied_rows("document_chunks")[0][5])           # float32, as the application passes it
    ids = lambda hits: [h["chunk_id"] for h in hits]
    assert len(ids(postgres.vector_search(stored, 5, "e1001"))) >= 3
    found = postgres.vector_search(stored, 5, "e1001")
    assert len({h["similarity"] for h in found}) == len(found), "equally similar chunks may come in any order"
    assert ids(found) == ids(oracle.vector_search(stored, 5, "e1001"))
    assert any("helmet" in h["chunk_text"] for h in postgres.keyword_search("helmet", 5, "e1001"))
    assert any(URDU_WORD in h["chunk_text"] for h in postgres.keyword_search(URDU_WORD, 5, "e1001"))
    indexes = {r[0] for r in pg_query("SELECT indexname FROM pg_indexes WHERE tablename = 'document_chunks'")}
    assert set(migrate.REBUILT_INDEXES) <= indexes


@pytest.mark.oracle26ai
def test_new_rows_get_ids_above_the_copied_ones(pg, small_set, make_user):
    from backend.storage.postgres.connection import transaction
    from backend.storage.postgres.documents import PostgresDocumentStore

    assert run() == 0
    highest = {name: pg_query(f"SELECT MAX({key}) FROM {name}")[0][0] for name, _, key in migrate.TABLES}
    with transaction() as conn:
        user_id = conn.execute(
            "INSERT INTO app_users (username, first_name, last_name, employee_no, department_id, designation, "
            "password_hash) SELECT 'n1', 'New', 'User', 'n1', MIN(department_id), 'Fitter', 'x' FROM departments "
            "RETURNING user_id").fetchone()[0]
        message_id = conn.execute("INSERT INTO chat_messages (session_id, role, content) SELECT MIN(session_id), 'user', "
                                  "'new' FROM chat_sessions RETURNING message_id").fetchone()[0]
    doc_id = PostgresDocumentStore().begin_ingest("/x/new.txt", "new.txt", "txt", "h", "KNOWLEDGE", None, None, False).doc_id
    assert user_id > highest["app_users"] and message_id > highest["chat_messages"] and doc_id > highest["documents"]


@pytest.mark.oracle26ai
def test_rows_in_postgres_refuse_the_run_unless_reset(pg, small_set, db, capsys):
    pg.sql("INSERT INTO departments (name) VALUES ('Leftover')")
    assert run() == 1
    output = capsys.readouterr().out
    assert "REFUSED" in output and "--reset" in output
    assert pg_counts()["departments"] == 1 and pg_counts()["app_users"] == 0

    assert run("--reset") == 0, capsys.readouterr().out
    names = {r[0] for r in pg_query("SELECT name FROM departments")}
    assert "Leftover" not in names and "Closed" in names
    assert pg_counts() == {name: db.count(f"pt_{name}") for name in migrate.COPY_ORDER}
    assert run("--reset") == 0                                          # again over a full copy
    assert pg_counts() == {name: db.count(f"pt_{name}") for name in migrate.COPY_ORDER}


@pytest.mark.oracle26ai
def test_a_failure_in_the_middle_rolls_everything_back(pg, small_set, capsys):
    pg.sql("CREATE FUNCTION pt_refuse_last() RETURNS trigger LANGUAGE plpgsql AS "
           "$$ BEGIN RAISE EXCEPTION 'planted failure'; END $$")
    pg.sql("CREATE TRIGGER pt_refuse_chunks BEFORE INSERT ON document_chunks FOR EACH ROW EXECUTE FUNCTION pt_refuse_last()")
    try:
        code = run()
        output = capsys.readouterr().out
        assert code == 1 and "ROLLED BACK" in output and "document_chunks" in output and "planted failure" in output, output
        assert set(pg_counts().values()) == {0}
        indexes = {r[0] for r in pg_query("SELECT indexname FROM pg_indexes WHERE tablename = 'document_chunks'")}
        assert set(migrate.REBUILT_INDEXES) <= indexes
    finally:
        pg.sql("DROP FUNCTION IF EXISTS pt_refuse_last() CASCADE")


def test_the_postgres_document_store_removes_nul_characters(pg):
    from backend.storage.postgres.documents import PostgresDocumentStore

    store = PostgresDocumentStore()
    doc_id = store.begin_ingest("/x/a\x00.txt", "a\x00.txt", "txt", "h1", "KNOWLEDGE", None, None, False).doc_id
    store.finish_ingest(doc_id, 1, [(1, "Wear\x00 a helmet\x00.")], [text_vector("helmet")])
    assert pg_query("SELECT d.file_name, d.file_path, c.chunk_text FROM documents d JOIN document_chunks c USING (doc_id)"
                    ) == [("a.txt", "/x/a.txt", "Wear a helmet.")]
    store.mark_failed(doc_id, "bad\x00 file")
    assert pg_query("SELECT error_message FROM documents")[0][0] == "bad file"
    store.mark_pending("/x/b\x00.txt", "b\x00.txt", "txt", "h2", "KNOWLEDGE", None, None)
    assert ("b.txt",) in pg_query("SELECT file_name FROM documents")


# ------------------------------------------------------------------ guards, the clock offset and the identities

@pytest.mark.oracle26ai
def test_run_refuses_when_the_application_uses_postgres(pg, small_set, monkeypatch, capsys):
    from backend.core.config import settings
    monkeypatch.setattr(settings, "db_backend", "postgres")
    assert run("--reset") == 1
    output = capsys.readouterr().out
    assert "REFUSED" in output and 'DB_BACKEND is "postgres"' in output
    assert set(pg_counts().values()) == {0}


@pytest.mark.oracle26ai
def test_run_refuses_while_something_answers_on_the_health_url(pg, small_set, monkeypatch, capsys):
    class StandIn(BaseHTTPRequestHandler):
        def do_GET(self):
            self.send_response(200)
            self.end_headers()
            self.wfile.write(b'{"status": "ok"}')

        def log_message(self, *args):
            pass

    server = ThreadingHTTPServer(("127.0.0.1", 0), StandIn)             # any free port, not the real 8000
    threading.Thread(target=server.serve_forever, daemon=True).start()
    try:
        monkeypatch.setattr(migrate, "APP_HEALTH_URL", f"http://127.0.0.1:{server.server_address[1]}/api/health")
        assert migrate.main(["run"]) == 1
        output = capsys.readouterr().out
        assert "REFUSED: the backend is running" in output and set(pg_counts().values()) == {0}
    finally:
        server.shutdown()
        server.server_close()
    assert migrate.main(["run"]) == 0, capsys.readouterr().out          # nothing answers any more


@pytest.mark.oracle26ai
def test_the_clock_offset_can_be_given_by_hand(pg, small_set, capsys):
    assert run("--clock-offset-hours", "2") == 0
    assert "--clock-offset-hours" in capsys.readouterr().out
    for table, column in (("documents", "uploaded_at"), ("documents", "indexed_at"), ("document_chunks", "created_at")):
        at = migrate.COPY_COLUMNS[table].index(column)
        before, after = oracle_rows(table), copied_rows(table)
        assert before and [r[at] - timedelta(hours=2) for r in before] == [r[at] for r in after], (table, column)
    assert [r[3] for r in oracle_rows("chat_sessions")] == [r[3] for r in copied_rows("chat_sessions")]     # not shifted
    assert migrate.main(["verify", "--clock-offset-hours", "2"]) == 0, capsys.readouterr().out
    assert migrate.main(["verify", "--clock-offset-hours", "3"]) == 1


@pytest.mark.oracle26ai
def test_identities_restart_at_oracles_next_value_when_it_is_ahead(pg, small_set, db, capsys):
    for n in range(3):
        db.execute("INSERT INTO pt_departments (name) VALUES (:n)", {"n": f"gone {n}"})
    db.execute("DELETE FROM pt_departments WHERE name LIKE 'gone %'")           # their ids must never be used again
    connection = get_connection()
    try:
        cur = connection.cursor()
        oracle_next = migrate._oracle_next(cur)["departments"]
        cur.execute("SELECT MAX(department_id) FROM pt_departments")
        highest = cur.fetchone()[0]
    finally:
        connection.close()
    assert oracle_next > highest + 1

    assert run() == 0
    line = next(l for l in capsys.readouterr().out.splitlines() if l.split()[:2] == ["departments", str(oracle_next)])
    assert line.split()[1:] == [str(oracle_next), str(highest + 1), str(oracle_next)]
    new_id = pg.sql("INSERT INTO departments (name) VALUES ('New') RETURNING department_id")[0][0]
    assert new_id == oracle_next


# ------------------------------------------------------------------ verify

@pytest.mark.oracle26ai
def test_verify_finds_no_difference_after_run_and_finds_changed_values(pg, small_set, db, capsys):
    assert run() == 0
    capsys.readouterr()
    before = pg_counts()
    code = migrate.main(["verify"])
    output = capsys.readouterr().out
    assert code == 0 and "RESULT: IDENTICAL" in output, output
    assert pg_counts() == before == {name: db.count(f"pt_{name}") for name in migrate.COPY_ORDER}

    department = pg.sql("UPDATE departments SET is_active = NOT is_active WHERE name = 'Closed' RETURNING department_id")[0][0]
    audit_id = pg.sql("UPDATE audit_log SET details = jsonb_set(details, '{nested,a}', '\"changed\"') "
                      "WHERE action = 'TEST' RETURNING audit_id")[0][0]
    chunk_id = pg.sql("UPDATE document_chunks SET embedding = (SELECT embedding FROM document_chunks "
                      "ORDER BY chunk_id DESC LIMIT 1) WHERE chunk_id = (SELECT MIN(chunk_id) FROM document_chunks) "
                      "RETURNING chunk_id")[0][0]
    message_id = pg.sql("DELETE FROM chat_messages WHERE message_id = (SELECT MAX(message_id) FROM chat_messages) "
                        "RETURNING message_id")[0][0]
    pg.sql("UPDATE app_users SET password_hash = 'tampered-hash-value' WHERE username = 'e1001'")

    code = migrate.main(["verify"])
    output = capsys.readouterr().out
    assert code == 1 and "DIFFERENCE(S)" in output, output
    for expected in (f"department_id {department}: is_active differs", f"audit_id {audit_id}: details differs",
                     f"chunk_id {chunk_id}: embedding differs", f"message_id {message_id}: missing in PostgreSQL",
                     "password_hash differs"):
        assert expected in output, (expected, output)
    assert "tampered-hash-value" not in output and "argon2" not in output           # hashes are never printed
