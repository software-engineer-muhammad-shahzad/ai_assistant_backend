"""PostgreSQL storage, part 1: documents, chunks, ingestion and hybrid search.

These tests run on a THROWAWAY PostgreSQL server (tests/pg_test_server.py) and are skipped when PG_TEST_PORT is not set.
They never touch the real safety_ai database. Tests that need no server (the backend choice, the lazy import) always run."""
from __future__ import annotations

import os
import subprocess
import sys
from array import array
from datetime import timedelta
from types import SimpleNamespace

import pytest

from backend.core.config import settings
from backend.core.timeutil import utcnow
from fakes import text_vector

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
FILLER = ("The employer must make sure that every worker receives training before starting any task on site and that "
          "supervisors check the work area regularly and record any unsafe condition. ")
NOISE = "Hearing protection is required where noise exceeds 85 decibels in the plant."
CERT = "Calibration certificate CAL-GD-2026-0457 serial GD4-77213 next calibration due 10 January 2027 technician Kamran Aziz."
URDU = "شور والے علاقوں میں سماعت کی حفاظت ضروری ہے safety rules."


def vec(text):
    return array("f", text_vector(text))


def add(pg, name, texts, source="KNOWLEDGE", owner=None, expires=None, origin=None, status="READY", pages=None):
    """Store a document with one chunk per text (the fake embedder's vectors). Returns its doc_id."""
    texts = [texts] if isinstance(texts, str) else texts
    path = f"/files/{owner or 'kb'}/{name}"
    if origin:
        pg.documents.mark_pending(path, name, "txt", f"hash-{name}", source, owner, expires, origin)
    start = pg.documents.begin_ingest(path, name, "txt", f"hash-{name}", source, owner, expires, True)
    pg.documents.finish_ingest(start.doc_id, 1, [((pages or [1] * len(texts))[i], t) for i, t in enumerate(texts)],
                               [vec(t) for t in texts])
    if status != "READY":
        pg.sql("UPDATE documents SET status = %s WHERE doc_id = %s", (status, start.doc_id))
    return start.doc_id


def names(rows):
    return [r["file_name"] for r in rows]


# ------------------------------------------------------------------ no server needed

def test_the_backend_setting_selects_the_postgres_stores(monkeypatch):
    from backend import storage as storage_module
    from backend.storage.postgres.chunks import PostgresChunkSearch
    from backend.storage.postgres.documents import PostgresDocumentStore
    from backend.storage.postgres.health import PostgresHealth

    built = storage_module._build("postgres")                                         # no connection is made here
    assert isinstance(built.documents, PostgresDocumentStore) and isinstance(built.chunks, PostgresChunkSearch)
    assert isinstance(built.health, PostgresHealth)
    for name in ("users", "departments", "permissions", "audit", "chats", "monitor"):           # every store is real now
        assert type(getattr(built, name)).__module__.startswith("backend.storage.postgres"), name
    with pytest.raises(RuntimeError, match="not supported"):
        storage_module._build("mysql")


@pytest.mark.oracle26ai
def test_oracle_mode_never_imports_psycopg():
    code = "import backend.main, sys; print('psycopg' in sys.modules, 'pgvector' in sys.modules)"
    out = subprocess.run([sys.executable, "-c", code], cwd=ROOT, capture_output=True, text=True,
                         env={**os.environ, "DB_BACKEND": "oracle"}).stdout
    assert out.strip().splitlines()[-1] == "False False"


def test_the_pool_is_not_opened_until_it_is_used():
    from backend.storage.postgres import connection
    connection.close_pool()
    assert connection._pool is None


def test_keyword_words_of_a_question():
    from backend.storage.postgres.chunks import build_text_query
    assert build_text_query("what are the source of noise?") == "source or noise"
    assert build_text_query("CAL-GD-2026-0457") == "cal-gd-2026-0457"
    assert build_text_query("what is the") is None and build_text_query("?!") is None
    assert build_text_query("سماعت حفاظت") == "سماعت or حفاظت"


def test_the_keyword_gate_follows_the_backend(monkeypatch):
    monkeypatch.setattr(settings, "db_backend", "oracle")
    assert settings.keyword_gate() == settings.keyword_min_score and settings.keyword_gate_name() == "KEYWORD_MIN_SCORE"
    monkeypatch.setattr(settings, "db_backend", "postgres")
    assert settings.keyword_gate() == settings.pg_keyword_min_rank == 0.09 and settings.keyword_gate_name() == "PG_KEYWORD_MIN_RANK"


# ------------------------------------------------------------------ documents: the ingestion cycle

def test_a_document_goes_from_pending_to_ready_with_its_chunks(pg):
    pg.documents.mark_pending("/kb/a.txt", "a.txt", "txt", "h1", "KNOWLEDGE", None, None)
    assert pg.sql("SELECT status FROM documents") == [("PENDING",)]
    assert [d["file_path"] for d in pg.documents.unfinished()] == ["/kb/a.txt"]
    start = pg.documents.begin_ingest("/kb/a.txt", "a.txt", "txt", "h1", "KNOWLEDGE", None, None, False)
    assert start.skipped is False and pg.sql("SELECT status FROM documents") == [("PROCESSING",)]
    pg.documents.finish_ingest(start.doc_id, 3, [(1, "first chunk"), (2, "second chunk")], [vec("first chunk"), vec("second chunk")])
    row = pg.sql("SELECT status, page_count, chunk_count, indexed_at IS NOT NULL, error_message FROM documents")[0]
    assert row == ("READY", 3, 2, True, None)
    assert pg.sql("SELECT chunk_index, page_number, chunk_text FROM document_chunks ORDER BY chunk_index") == [(0, 1, "first chunk"), (1, 2, "second chunk")]
    assert pg.documents.unfinished() == [] and pg.health.counts() == {"documents": 1, "chunks": 2}


def test_the_same_ready_file_is_skipped_unless_forced_and_a_new_version_replaces_the_old(pg):
    first = add(pg, "a.txt", "old text about ladders")
    again = pg.documents.begin_ingest("/files/kb/a.txt", "a.txt", "txt", "hash-a.txt", "KNOWLEDGE", None, None, False)
    assert again.skipped is True and again.doc_id is None
    forced = pg.documents.begin_ingest("/files/kb/a.txt", "a.txt", "txt", "hash-a.txt", "KNOWLEDGE", None, None, True)
    assert forced.skipped is False and forced.doc_id != first
    assert pg.sql("SELECT count(*) FROM documents") == [(1,)] and pg.sql("SELECT count(*) FROM document_chunks") == [(0,)]   # old chunks went
    changed = pg.documents.begin_ingest("/files/kb/a.txt", "a.txt", "txt", "another-hash", "KNOWLEDGE", None, None, False)
    assert changed.skipped is False


def test_where_a_file_came_from_survives_the_indexing(pg):
    add(pg, "cert.txt", CERT, source="USER_UPLOAD", owner="e1001", origin="CHAT")
    add(pg, "tab.txt", NOISE, source="USER_UPLOAD", owner="e1001")
    assert {r[0]: r[1] for r in pg.sql("SELECT file_name, origin FROM documents")} == {"cert.txt": "CHAT", "tab.txt": "UPLOADS"}
    assert pg.documents.list_own("e1001")[0]["origin"] in ("CHAT", "UPLOADS")
    pg.documents.mark_pending("/files/e1001/cert.txt", "cert.txt", "txt", "hash-cert.txt", "USER_UPLOAD", "e1001", None, "UPLOADS")
    assert dict(pg.sql("SELECT file_name, origin FROM documents"))["cert.txt"] == "CHAT"        # same READY file: unchanged
    pg.documents.mark_pending("/files/e1001/cert.txt", "cert.txt", "txt", "new-hash", "USER_UPLOAD", "e1001", None, "UPLOADS")
    assert dict(pg.sql("SELECT file_name, origin FROM documents"))["cert.txt"] == "UPLOADS"     # a new version from another place


def test_failed_pending_and_the_error_text(pg):
    doc = add(pg, "a.txt", "text")
    pg.documents.mark_failed(doc, "x" * 3000)
    assert pg.sql("SELECT status, length(error_message) FROM documents") == [("FAILED", 1000)]
    pg.documents.set_pending(doc)
    assert pg.sql("SELECT status, error_message FROM documents") == [("PENDING", None)]


def test_times_are_naive_utc(pg):
    add(pg, "a.txt", "text", source="USER_UPLOAD", owner="e1001", expires=utcnow() + timedelta(days=5))
    row = pg.documents.list_own("e1001")[0]
    for key in ("uploaded_at", "indexed_at", "expires_at"):
        assert row[key].tzinfo is None, key
    assert abs((row["uploaded_at"] - utcnow()).total_seconds()) < 30
    assert 4.9 < (row["expires_at"] - utcnow()).total_seconds() / 86400 < 5.01


def test_reading_and_listing_documents(pg):
    kb = add(pg, "kb.txt", "knowledge text")
    mine = add(pg, "mine.txt", "my text", source="USER_UPLOAD", owner="e1001")
    theirs = add(pg, "theirs.txt", "their text", source="USER_UPLOAD", owner="e1002")
    assert pg.documents.get(kb) == {"file_path": "/files/kb/kb.txt", "source_type": "KNOWLEDGE", "owner_user": None}
    assert pg.documents.get(99999) is None
    assert pg.documents.get_own(mine, "e1001")["file_name"] == "mine.txt" and pg.documents.get_own(mine, "e1002") is None
    assert pg.documents.get_own(kb, "e1001") is None
    assert sorted(d["file_name"] for d in pg.documents.list_visible("e1001", None)) == ["kb.txt", "mine.txt"]       # not theirs.txt
    assert [d["file_name"] for d in pg.documents.list_visible("e1001", "knowledge")] == ["kb.txt"]
    assert [d["file_name"] for d in pg.documents.list_own("e1001")] == ["mine.txt"] and theirs
    items, total = pg.documents.list_own_page("e1001", 1, 10)
    assert total == 1 and items[0]["doc_id"] == mine and set(items[0]) >= {"origin", "chat_session_id", "expires_at"}
    assert pg.documents.knowledge_exists("/files/kb/kb.txt") and not pg.documents.knowledge_exists("/files/e1001/mine.txt")
    assert pg.documents.user_upload_exists("e1001", "/files/e1001/mine.txt") and not pg.documents.user_upload_exists("e1002", "/files/e1001/mine.txt")
    assert pg.documents.file_path_in_use("/files/kb/kb.txt") and not pg.documents.file_path_in_use("/nowhere")
    found, chunks = pg.documents.inspect_by_path("/files/kb/kb.txt")
    assert found["doc_id"] == kb and chunks == 1 and pg.documents.inspect_by_path("/nowhere") == (None, 0)
    assert pg.documents.find_own_by_name("e1001", "mine.txt")["doc_id"] == mine and pg.documents.find_own_by_name("e1002", "mine.txt") is None


def test_deleting_documents_removes_their_chunks(pg):
    kb = add(pg, "kb.txt", ["one", "two"])
    mine = add(pg, "mine.txt", "mine", source="USER_UPLOAD", owner="e1001")
    assert pg.documents.delete_own(mine, "e1002") is None and pg.documents.delete_knowledge(mine) is None
    deleted = pg.documents.delete_own(mine, "e1001")
    assert deleted == {"file_name": "mine.txt", "file_path": "/files/e1001/mine.txt", "origin": "UPLOADS"}
    result = pg.documents.delete_knowledge(kb)
    assert (result.file_path, result.source_type, result.still_used) == ("/files/kb/kb.txt", "KNOWLEDGE", False)
    assert pg.documents.delete_knowledge(kb) is None
    assert pg.sql("SELECT count(*) FROM documents") == [(0,)] and pg.sql("SELECT count(*) FROM document_chunks") == [(0,)]


def test_expired_uploads_are_deleted_completely_and_described(pg):
    old = add(pg, "old.txt", ["a", "b"], source="USER_UPLOAD", owner="e1001", expires=utcnow() - timedelta(minutes=1), origin="CHAT")
    add(pg, "fresh.txt", "c", source="USER_UPLOAD", owner="e1001", expires=utcnow() + timedelta(days=1))
    add(pg, "kb.txt", "d")                                                              # knowledge never expires
    removed = pg.documents.delete_expired_uploads(utcnow())
    assert removed == [{"doc_id": old, "file_name": "old.txt", "file_path": "/files/e1001/old.txt", "owner_user": "e1001", "origin": "CHAT"}]
    assert sorted(r[0] for r in pg.sql("SELECT file_name FROM documents")) == ["fresh.txt", "kb.txt"]
    assert pg.sql("SELECT count(*) FROM document_chunks") == [(2,)] and pg.documents.delete_expired_uploads(utcnow()) == []


def test_the_lists_of_the_search_in_panel(pg):
    for n in range(7):
        add(pg, f"manual_{n}.txt", f"text {n}")
    add(pg, "50%_done.txt", "percent")
    add(pg, "failed.txt", "x", status="FAILED")
    soon = utcnow() + timedelta(days=2)
    mine = add(pg, "mine_a.txt", "a", source="USER_UPLOAD", owner="e1001", expires=soon, origin="CHAT")
    add(pg, "mine_old.txt", "b", source="USER_UPLOAD", owner="e1001", expires=utcnow() - timedelta(days=1))
    add(pg, "theirs.txt", "c", source="USER_UPLOAD", owner="e1002")
    items, total = pg.documents.list_selectable("KNOWLEDGE", None, None, 1, 3, utcnow())
    assert total == 8 and [i["file_name"] for i in items] == ["50%_done.txt", "manual_0.txt", "manual_1.txt"]   # A to Z, READY only
    assert [i["file_name"] for i in pg.documents.list_selectable("KNOWLEDGE", None, None, 3, 3, utcnow())[0]] == ["manual_5.txt", "manual_6.txt"]
    assert [i["file_name"] for i in pg.documents.list_selectable("KNOWLEDGE", None, "MANUAL_4", 1, 10, utcnow())[0]] == ["manual_4.txt"]
    assert [i["file_name"] for i in pg.documents.list_selectable("KNOWLEDGE", None, "%", 1, 10, utcnow())[0]] == ["50%_done.txt"]    # % is plain
    assert pg.documents.list_selectable("KNOWLEDGE", None, "_", 1, 10, utcnow())[1] == 8                                                # every name has an _
    own, own_total = pg.documents.list_selectable("USER_UPLOAD", "e1001", None, 1, 10, utcnow())
    assert own_total == 1 and own[0]["doc_id"] == mine and own[0]["origin"] == "CHAT"                    # not expired, not theirs
    assert pg.documents.valid_ids([mine], "USER_UPLOAD", "e1001", utcnow()) == {mine}
    assert pg.documents.valid_ids([mine], "USER_UPLOAD", "e1002", utcnow()) == set()                      # another user's file
    assert pg.documents.valid_ids([mine], "KNOWLEDGE", None, utcnow()) == set()                           # wrong kind
    assert pg.documents.valid_ids([mine], "USER_UPLOAD", "e1001", utcnow() + timedelta(days=3)) == set()  # expired by then
    assert pg.documents.valid_ids([], "USER_UPLOAD", "e1001", utcnow()) == set()
    assert pg.documents.names_of([mine, 99999]) == {mine: "mine_a.txt"}


def test_chat_attachments_and_the_chats_that_use_them(pg):
    pg.sql("INSERT INTO departments (name) VALUES ('Ops')")
    pg.sql("INSERT INTO app_users (username, first_name, last_name, employee_no, department_id, designation, password_hash) "
           "VALUES ('e1001','Sara','Khan','e1001',1,'Operator','x')")
    pg.sql("INSERT INTO chat_sessions (user_id, title, attached_file_name) VALUES (1, 'one', 'cert.txt'), (1, 'two', 'cert.txt'), (1, 'three', NULL)")
    add(pg, "cert.txt", CERT, source="USER_UPLOAD", owner="e1001", origin="CHAT")
    add(pg, "tab.txt", NOISE, source="USER_UPLOAD", owner="e1001")
    pg.documents.set_chat_session("e1001", "cert.txt", 1)
    pg.documents.set_chat_session("e1001", "cert.txt", 2)                                 # already recorded: unchanged
    pg.documents.set_chat_session("e1001", "tab.txt", 1)                                  # not a chat file: ignored
    assert pg.sql("SELECT file_name, chat_session_id FROM documents ORDER BY file_name") == [("cert.txt", 1), ("tab.txt", None)]
    assert pg.documents.chat_files_of("e1001", 1, 1, "cert.txt") == []                    # session 2 still has it attached
    pg.sql("UPDATE chat_sessions SET is_deleted = true WHERE session_id = 2")
    assert [f["file_name"] for f in pg.documents.chat_files_of("e1001", 1, 1, "cert.txt")] == ["cert.txt"]


def test_urdu_names_and_text_are_stored_and_read_back(pg):
    doc = add(pg, "رپورٹ.txt", URDU)
    assert pg.documents.get(doc)["file_path"] == "/files/kb/رپورٹ.txt"
    assert pg.chunks.texts([pg.sql("SELECT chunk_id FROM document_chunks")[0][0]]).popitem()[1] == URDU


# ------------------------------------------------------------------ vector search

def test_the_vector_search_orders_by_cosine_similarity(pg):
    add(pg, "noise.txt", NOISE)
    add(pg, "cert.txt", CERT)
    add(pg, "urdu.txt", URDU)
    rows = pg.chunks.vector_search(vec("noise decibels hearing protection plant"), 3, "e1001")
    assert names(rows)[0] == "noise.txt" and [r["similarity"] for r in rows] == sorted((r["similarity"] for r in rows), reverse=True)
    assert 0 < rows[0]["similarity"] <= 1 and set(rows[0]) == {"chunk_id", "doc_id", "file_name", "page_number", "chunk_index", "chunk_text", "similarity"}
    exact = pg.chunks.vector_search(vec(CERT), 1, None)[0]
    assert exact["file_name"] == "cert.txt" and exact["similarity"] == 1.0                 # similarity = 1 - distance
    assert len(pg.chunks.vector_search(vec(CERT), 2, None)) == 2 and pg.chunks.vector_search(vec(CERT), 3, None)[0]["page_number"] == 1


def test_the_allowed_documents_apply_to_the_vector_search(pg):
    kb = add(pg, "kb.txt", NOISE)
    mine = add(pg, "mine.txt", CERT, source="USER_UPLOAD", owner="e1001")
    theirs = add(pg, "theirs.txt", "Calibration certificate private to e1002 due 2030", source="USER_UPLOAD", owner="e1002")
    expired = add(pg, "expired.txt", "Calibration certificate expired upload", source="USER_UPLOAD", owner="e1001", expires=utcnow() - timedelta(days=1))
    add(pg, "failed.txt", "Calibration certificate failed document", status="FAILED")
    add(pg, "pending.txt", "Calibration certificate pending document", status="PENDING")
    q = vec("calibration certificate noise")

    def search(scope, owner="e1001"):
        return sorted(set(names(pg.chunks.vector_search(q, 50, owner, scope))))
    assert search(None) == ["kb.txt", "mine.txt"]                                          # default: knowledge + MY uploads, READY, not expired
    assert search({"knowledge": "all", "uploads": "all"}) == ["kb.txt", "mine.txt"]
    assert search({"knowledge": "all", "uploads": None}) == ["kb.txt"]
    assert search({"knowledge": None, "uploads": "all"}) == ["mine.txt"]
    assert search({"knowledge": None, "uploads": None}) == []
    assert search({"knowledge": [kb], "uploads": None}) == ["kb.txt"]
    assert search({"knowledge": [kb], "uploads": [mine]}) == ["kb.txt", "mine.txt"]
    assert search({"knowledge": None, "uploads": [mine]}) == ["mine.txt"]
    assert search({"knowledge": [], "uploads": None}) == []                                # an empty selection finds nothing
    assert search({"knowledge": None, "uploads": [theirs]}) == []                          # another user's id never works
    assert search({"knowledge": None, "uploads": [expired]}) == []                         # expired
    assert search({"knowledge": [mine], "uploads": None}) == []                            # an upload id given as knowledge
    assert search(None, owner=None) == ["kb.txt"] and search({"knowledge": None, "uploads": "all"}, owner=None) == []
    assert search(None, owner="e1002") == ["kb.txt", "theirs.txt"]


def test_a_strong_filter_still_returns_enough_rows(pg):
    """Without iterative index scans a filtered HNSW search can come back short. 300 knowledge chunks are closer to the
    question than the user's own 6 chunks, and the search is limited to the user's uploads."""
    near = [f"calibration certificate noise decibels number {n}" for n in range(300)]
    add(pg, "kb.txt", near, pages=list(range(300)))
    add(pg, "mine.txt", [f"forklift ladder number {n}" for n in range(6)], source="USER_UPLOAD", owner="e1001")
    pg.sql("ANALYZE")
    rows = pg.chunks.vector_search(vec("calibration certificate noise decibels"), 5, "e1001", {"knowledge": None, "uploads": "all"})
    assert len(rows) == 5 and set(names(rows)) == {"mine.txt"}


def test_single_chunks_similarities_and_texts(pg):
    doc = add(pg, "a.txt", ["first chunk about noise", "second chunk about ladders", "third chunk"], pages=[1, 1, 2])
    q = vec("second chunk about ladders")
    chunk = pg.chunks.get_chunk(doc, 1, q)
    assert chunk["file_name"] == "a.txt" and chunk["chunk_index"] == 1 and chunk["similarity"] == 1.0 and chunk["page_number"] == 1
    assert pg.chunks.get_chunk(doc, 7, q) is None
    ids = [r[0] for r in pg.sql("SELECT chunk_id FROM document_chunks ORDER BY chunk_index")]
    sims = pg.chunks.similarities(ids, q)
    assert sims[ids[1]] == 1.0 and sims[ids[0]] < 1.0 and pg.chunks.similarities([], q) == {}
    assert pg.chunks.texts(ids[:2] + [999999]) == {ids[0]: "first chunk about noise", ids[1]: "second chunk about ladders"}
    assert [c["chunk_index"] for c in pg.chunks.document_chunks(doc)] == [0, 1, 2] and pg.chunks.document_chunks(doc)[2]["page_number"] == 2
    pg.sql("UPDATE documents SET status = 'PENDING' WHERE doc_id = %s", (doc,))
    assert pg.chunks.get_chunk(doc, 1, q) is None                                          # only READY documents


# ------------------------------------------------------------------ keyword search

def make_keyword_corpus(pg):
    for name, extra in (("noise", NOISE), ("cert", CERT), ("urdu", URDU), ("ladder", "Ladders must be inspected before every use.")):
        add(pg, f"{name}.txt", (FILLER + extra + " " + FILLER)[:1200])


def test_keyword_search_finds_english_urdu_and_code_words(pg):
    make_keyword_corpus(pg)
    assert names(pg.chunks.keyword_search("noise", 5, None)) == ["noise.txt"]
    assert names(pg.chunks.keyword_search("what is the noise limit in the plant?", 5, None)) == ["noise.txt"]
    assert names(pg.chunks.keyword_search("سماعت", 5, None)) == ["urdu.txt"]                  # the Urdu word
    assert names(pg.chunks.keyword_search("حفاظت safety", 5, None))[0] == "urdu.txt"          # Urdu and English together
    for code in ("CAL-GD-2026-0457", "cal-gd-2026-0457", "GD4-77213", "2026"):                 # code tokens, any case, or a part
        assert names(pg.chunks.keyword_search(code, 5, None)) == ["cert.txt"], code
    assert names(pg.chunks.keyword_search("Kamran Aziz", 5, None)) == ["cert.txt"]
    assert pg.chunks.keyword_search("forklift", 5, None) == []                                 # no such word anywhere


def test_keyword_ranks_and_shape(pg):
    make_keyword_corpus(pg)
    one = pg.chunks.keyword_search("technician", 5, None)[0]                                         # one word, once in the chunk
    two = pg.chunks.keyword_search("calibration certificate", 5, None)[0]
    four = pg.chunks.keyword_search("calibration certificate next due", 5, None)[0]
    assert 0.09 <= one["keyword_score"] < two["keyword_score"] <= four["keyword_score"] < 1         # more words in the passage, higher rank
    assert one["keyword_score"] == pytest.approx(0.091, abs=0.001)                                  # the smallest rank a match can have
    assert set(one) == {"chunk_id", "doc_id", "file_name", "page_number", "chunk_index", "chunk_text", "keyword_score", "keyword_rank"}
    ranked = pg.chunks.keyword_search("safety officer training", 5, None)
    assert [r["keyword_rank"] for r in ranked] == list(range(1, len(ranked) + 1))
    assert [r["keyword_score"] for r in ranked] == sorted((r["keyword_score"] for r in ranked), reverse=True)
    assert len(pg.chunks.keyword_search("training", 2, None)) == 2


def test_keyword_search_survives_odd_questions(pg):
    make_keyword_corpus(pg)
    for odd in ("what is the", "?!", "", "a", "'; DROP TABLE documents; --", 'noise "decibels', "noise & | ! ( ) :*", "or and not", "-noise-", "noise OR"):
        pg.chunks.keyword_search(odd, 5, None)                                                      # never raises
    assert pg.sql("SELECT count(*) FROM documents") == [(4,)]
    assert names(pg.chunks.keyword_search('"noise" (decibels)', 5, None)) == ["noise.txt"]
    assert pg.chunks.keyword_query("what are the source of noise?") == "source or noise" and pg.chunks.keyword_query("the") is None


def test_the_allowed_documents_apply_to_the_keyword_search(pg):
    kb = add(pg, "kb.txt", "Calibration certificate for the plant noise survey")
    mine = add(pg, "mine.txt", "Calibration certificate CAL-GD-2026-0457", source="USER_UPLOAD", owner="e1001")
    theirs = add(pg, "theirs.txt", "Calibration certificate private to e1002", source="USER_UPLOAD", owner="e1002")
    expired = add(pg, "expired.txt", "Calibration certificate expired", source="USER_UPLOAD", owner="e1001", expires=utcnow() - timedelta(days=1))
    add(pg, "failed.txt", "Calibration certificate failed", status="FAILED")

    def search(scope, owner="e1001"):
        return sorted(set(names(pg.chunks.keyword_search("calibration certificate", 50, owner, scope))))
    assert search(None) == ["kb.txt", "mine.txt"] and search({"knowledge": "all", "uploads": None}) == ["kb.txt"]
    assert search({"knowledge": None, "uploads": "all"}) == ["mine.txt"] and search({"knowledge": None, "uploads": None}) == []
    assert search({"knowledge": [kb], "uploads": None}) == ["kb.txt"] and search({"knowledge": None, "uploads": [mine]}) == ["mine.txt"]
    assert search({"knowledge": None, "uploads": [theirs]}) == [] and search({"knowledge": None, "uploads": [expired]}) == []
    assert search(None, owner=None) == ["kb.txt"] and search(None, owner="e1002") == ["kb.txt", "theirs.txt"]
    assert names(pg.chunks.keyword_search("CAL-GD-2026-0457", 5, "e1002")) == []                  # a code in another user's file
    assert names(pg.chunks.keyword_search("CAL-GD-2026-0457", 5, "e1001")) == ["mine.txt"]


# ------------------------------------------------------------------ hybrid search and the shared selection rules

@pytest.fixture
def hybrid(pg, monkeypatch):
    """The search features (RRF fusion, selection rules) running on the PostgreSQL stores."""
    from backend.features.search import search as search_module
    from backend.features.search import selection as selection_module
    storage_double = type("S", (), {"chunks": pg.chunks, "documents": pg.documents})()
    monkeypatch.setattr(search_module, "storage", lambda: storage_double)
    monkeypatch.setattr(settings, "db_backend", "postgres")
    monkeypatch.setattr(settings, "pg_keyword_min_rank", 0.09)
    return SimpleNamespace(search=search_module, selection=selection_module)


def test_hybrid_search_fuses_the_vector_and_keyword_results(hybrid, pg, fake_embed):
    make_keyword_corpus(pg)
    rows = hybrid.search.hybrid_search("noise decibels plant", 10, "e1001")
    assert rows[0]["file_name"] == "noise.txt" and rows[0]["vector_rank"] == 1 and rows[0]["keyword_rank"] == 1
    assert rows[0]["rrf_score"] == pytest.approx(2 / (settings.rrf_k + 1), abs=1e-5) and rows[0]["keyword_score"] > 0
    only_vector = hybrid.search.search_by_mode("noise decibels plant", 10, "vector", "e1001")
    assert all(r["keyword_rank"] is None for r in only_vector)


def test_a_code_passes_the_keyword_gate_when_the_vector_search_is_unsure(hybrid, pg, fake_embed):
    make_keyword_corpus(pg)
    result = hybrid.selection.select_chunks("GD4-77213", "e1001")
    assert result.best_vector is not None and result.best_vector < settings.min_similarity            # the vector side is NOT convinced
    assert result.answers_because == "keyword" and result.top_keyword == pytest.approx(0.091, abs=0.001)
    assert [c["file_name"] for c in result.chunks] == ["cert.txt"]
    urdu = hybrid.selection.select_chunks("سماعت", "e1001")
    assert urdu.answers_because in ("keyword", "vector+keyword") and "urdu.txt" in [c["file_name"] for c in urdu.chunks]


def test_a_question_without_evidence_passes_nothing(hybrid, pg, fake_embed):
    make_keyword_corpus(pg)
    nothing = hybrid.selection.select_chunks("hydrogen sulphide alarm threshold", "e1001")
    assert nothing.chunks == [] and nothing.answers_because is None


def test_a_stricter_gate_needs_more_than_one_word(hybrid, pg, fake_embed, monkeypatch):
    make_keyword_corpus(pg)
    monkeypatch.setattr(settings, "pg_keyword_min_rank", 0.17)
    assert hybrid.selection.select_chunks("GD4-77213", "e1001").chunks == []                       # one word: rank 0.091 < 0.17
    assert hybrid.selection.select_chunks("calibration certificate due", "e1001").answers_because in ("keyword", "vector+keyword")


def test_the_selection_rules_work_inside_a_scope_and_on_one_document(hybrid, pg, fake_embed):
    kb = add(pg, "kb.txt", [NOISE, "More about noise in the plant and hearing protection.", "A third chunk about ladders."])
    mine = add(pg, "mine.txt", [CERT, "Second chunk of the certificate with the technician name."], source="USER_UPLOAD", owner="e1001")
    only_mine = hybrid.selection.select_chunks("calibration certificate", "e1001", scope={"knowledge": None, "uploads": [mine]})
    assert {c["file_name"] for c in only_mine.chunks} == {"mine.txt"}
    neighbour = hybrid.selection.select_chunks("calibration certificate", "e1001", scope={"knowledge": None, "uploads": [mine]})
    assert [c["chunk_index"] for c in neighbour.chunks] == [0, 1]                                    # the neighbour rule (next chunk)
    one = hybrid.selection.select_chunks("something unrelated entirely", "e1001", scope={"knowledge": [kb], "uploads": None}, relaxed=True)
    assert one.chunks and {c["file_name"] for c in one.chunks} == {"kb.txt"}                         # one document: always handed over
    capped = hybrid.selection.select_chunks("noise plant hearing", "e1001", scope={"knowledge": [kb], "uploads": None})
    assert len(capped.chunks) <= settings.max_chunks and [c["chunk_index"] for c in capped.chunks] == sorted(c["chunk_index"] for c in capped.chunks)


def test_health_counts_follow_the_data(pg):
    assert pg.health.counts() == {"documents": 0, "chunks": 0}
    add(pg, "a.txt", ["one", "two", "three"])
    assert pg.health.counts() == {"documents": 1, "chunks": 3}
