"""Documents: knowledge base upload / replace / delete / re-index, users' own documents and their expiry."""
from __future__ import annotations

import time
from datetime import timedelta
from pathlib import Path

import oracledb
import pytest

from backend.core.config import settings
from backend.core.timeutil import utcnow
from backend.features.documents import uploads, user_files
from backend.features.documents.ingestion import pipeline, worker
from backend.storage import storage
from backend.storage.oracle import documents as oracle_documents

MESSAGE_FULL = "Database storage limit reached (Oracle Free 12 GB). Contact the administrator."
TEXT = ("Ladders must be inspected before every use. Damaged ladders are reported to the supervisor "
        "and taken out of service at once. " * 12).encode()


def files(name="ladders.txt", data=TEXT, kind="text/plain"):
    return [("files", (name, data, kind))]


def names(client, path="/api/documents"):
    return sorted(d["file_name"] if "file_name" in d else d["name"] for d in client.get(path).json())


# ------------------------------------------------------------------ knowledge base

def test_admin_uploads_a_document_and_it_is_indexed(admin_client, inline_worker, db, audit_events):
    r = admin_client.post("/api/documents/upload", files=files())
    assert r.status_code == 200 and r.json()["accepted"] == [{"file_name": "ladders.txt", "size_bytes": len(TEXT)}]
    assert r.json()["rejected"] == []
    row = db.documents()["ladders.txt"]
    assert row["status"] == "READY" and row["source_type"] == "KNOWLEDGE" and row["chunk_count"] >= 1
    assert list(Path(settings.upload_staging_dir).iterdir()) == []            # the staging copy is removed after indexing
    listed = admin_client.get("/api/documents?source_type=KNOWLEDGE").json()
    assert [d["file_name"] for d in listed] == ["ladders.txt"] and listed[0]["can_reindex"] is False
    assert "file_path" not in listed[0]
    assert audit_events("DOC_UPLOAD")[0]["details"] == {"file_name": "ladders.txt", "size_bytes": len(TEXT), "source_type": "KNOWLEDGE"}


def test_uploading_the_same_name_again_replaces_the_document(admin_client, inline_worker, db, audit_events):
    admin_client.post("/api/documents/upload", files=files())
    first = db.documents()["ladders.txt"]["doc_id"]
    admin_client.post("/api/documents/upload", files=files())                       # same content: skipped, still one row
    admin_client.post("/api/documents/upload", files=files(data=TEXT + b" A new rule about ladders."))
    rows = db.documents()
    assert list(rows) == ["ladders.txt"] and rows["ladders.txt"]["status"] == "READY" and rows["ladders.txt"]["doc_id"] != first
    assert len(audit_events("DOC_REPLACE")) == 2 and len(audit_events("DOC_UPLOAD")) == 1
    assert db.count("document_chunks") == rows["ladders.txt"]["chunk_count"]


def test_rejected_files_are_explained(admin_client, inline_worker, monkeypatch, audit_events):
    monkeypatch.setattr(settings, "max_upload_mb", 1)
    r = admin_client.post("/api/documents/upload", files=[
        ("files", ("ok.txt", TEXT, "text/plain")),
        ("files", ("virus.exe", b"MZ", "application/octet-stream")),
        ("files", ("empty.txt", b"", "text/plain")),
        ("files", ("huge.txt", b"x" * (1024 * 1024 + 10), "text/plain")),
    ]).json()
    assert [a["file_name"] for a in r["accepted"]] == ["ok.txt"]
    reasons = {x["file_name"]: x["reason"] for x in r["rejected"]}
    assert "not a supported file type" in reasons["virus.exe"] and "is empty" in reasons["empty.txt"]
    assert "larger than the 1 MB limit" in reasons["huge.txt"]
    assert len([e for e in audit_events("DOC_UPLOAD") if not e["success"]]) == 3
    assert list(Path(settings.upload_staging_dir).glob(".*.part")) == []        # no half-written temp files left


@pytest.mark.parametrize("raw,clean", [("../../evil.txt", "evil.txt"), ("C:\\Users\\x\\a b (1).txt", "a b (1).txt"),
                                       ("CON.txt", "_CON.txt"), ("naughty<>:name?.TXT", "naughty___name_.txt"),
                                       ("حفاظت.txt", "حفاظت.txt"), ("  .hidden.txt", "hidden.txt"), ("noext", "noext")])
def test_file_names_are_made_safe(raw, clean):
    assert uploads.clean_filename(raw) == clean


def test_list_shows_the_callers_files_and_knowledge_but_not_other_peoples(admin_client, make_user, login, index_text):
    index_text("kb.txt", "Knowledge. " * 40)
    index_text("mine.txt", "Mine. " * 40, owner="e1001")
    index_text("theirs.txt", "Theirs. " * 40, owner="e1002")
    mine = login(make_user("e1001"))
    assert names(mine) == ["kb.txt", "mine.txt"]
    assert names(admin_client) == ["kb.txt"]
    assert names(mine, "/api/documents?source_type=KNOWLEDGE") == ["kb.txt"]
    assert names(mine, "/api/documents?source_type=user_upload") == ["mine.txt"]


def test_delete_removes_the_row_the_chunks_and_a_managed_file(admin_client, db, audit_events):
    folder = Path(settings.knowledge_base_dir)
    folder.mkdir(parents=True)
    path = folder / "old.txt"
    path.write_bytes(TEXT)
    assert pipeline.ingest_file(path).status == "INDEXED"
    doc_id = db.documents()["old.txt"]["doc_id"]
    assert admin_client.get("/api/documents").json()[0]["can_reindex"] is True      # the file is still there
    r = admin_client.delete(f"/api/documents/{doc_id}")
    assert r.json() == {"deleted": True, "file_removed": True} and not path.exists()
    assert db.count("documents") == 0 and db.count("document_chunks") == 0   # chunks went with the document
    assert audit_events("DOC_DELETE")[0]["details"]["file_name"] == "old.txt"
    assert admin_client.delete(f"/api/documents/{doc_id}").status_code == 404


def test_delete_leaves_files_outside_the_managed_folders(admin_client, index_text, db, tmp_path):
    index_text("outside.txt", "Outside text. " * 40)
    outside = tmp_path / "files" / "outside.txt"
    r = admin_client.delete(f"/api/documents/{db.documents()['outside.txt']['doc_id']}")
    assert r.json()["file_removed"] is False and outside.exists()


def test_knowledge_routes_do_not_touch_users_own_documents(admin_client, index_text, db):
    index_text("private.txt", "Private text. " * 40, owner="e1001")
    doc_id = db.documents()["private.txt"]["doc_id"]
    assert admin_client.delete(f"/api/documents/{doc_id}").status_code == 404
    assert admin_client.post(f"/api/documents/{doc_id}/reindex").status_code == 400
    assert "private.txt" in db.documents()


def test_reindex_needs_the_original_file(admin_client, db, monkeypatch, audit_events):
    queued = []
    monkeypatch.setattr("backend.features.documents.router.enqueue", lambda path, force=False, **kw: queued.append((str(path), force)))
    folder = Path(settings.knowledge_base_dir)
    folder.mkdir(parents=True)
    path = folder / "manual.txt"
    path.write_bytes(TEXT)
    pipeline.ingest_file(path)
    doc_id = db.documents()["manual.txt"]["doc_id"]
    r = admin_client.post(f"/api/documents/{doc_id}/reindex")
    assert r.json() == {"queued": True, "doc_id": doc_id} and queued == [(str(path.resolve()), True)]
    assert db.documents()["manual.txt"]["status"] == "PENDING"
    assert audit_events("DOC_REINDEX")
    path.unlink()                                                                   # the file is gone
    gone = admin_client.post(f"/api/documents/{doc_id}/reindex")
    assert gone.status_code == 409 and "Upload the file again" in gone.json()["detail"]
    assert admin_client.post("/api/documents/987654/reindex").status_code == 404


def test_documents_need_the_right_to_manage_them(make_user, login, inline_worker):
    client = login(make_user("e1001"))
    assert client.post("/api/documents/upload", files=files()).status_code == 403
    assert client.delete("/api/documents/1").status_code == 403
    assert client.post("/api/documents/1/reindex").status_code == 403
    assert client.get("/api/documents").status_code == 200                           # everyone may list


def test_the_background_worker_indexes_uploads(admin_client, db):
    worker.start_worker()
    assert admin_client.post("/api/documents/upload", files=files("bg.txt")).status_code == 200
    staging = Path(settings.upload_staging_dir)
    deadline = time.time() + 60
    while time.time() < deadline and (db.documents().get("bg.txt", {}).get("status") != "READY" or list(staging.iterdir())):
        time.sleep(0.3)                                  # READY first, then the worker removes the staged copy
    assert db.documents()["bg.txt"]["status"] == "READY"
    assert list(staging.iterdir()) == []


def test_unfinished_documents_are_picked_up_after_a_restart(tmp_path, db, monkeypatch):
    here, gone = tmp_path / "here.txt", tmp_path / "gone.txt"
    for p in (here, gone):
        p.write_bytes(TEXT)
        pipeline.mark_pending(p)
    gone.unlink()
    queued = []
    monkeypatch.setattr(worker, "enqueue", lambda path, **kw: queued.append(Path(path).name))
    worker.requeue_unfinished()
    assert queued == ["here.txt"]
    rows = db.documents()
    assert rows["here.txt"]["status"] == "PENDING"
    assert rows["gone.txt"]["status"] == "FAILED" and "missing from disk" in rows["gone.txt"]["error_message"]


def test_a_document_without_text_ends_as_failed_and_is_shown(admin_client, inline_worker, db):
    admin_client.post("/api/documents/upload", files=files("blank.txt", b"   \n  "))
    row = db.documents()["blank.txt"]
    assert row["status"] == "FAILED" and "No text could be extracted" in row["error_message"]
    listed = admin_client.get("/api/documents").json()[0]
    assert listed["status"] == "FAILED" and "No text" in listed["error_message"]


# ------------------------------------------------------------------ the database is full (Oracle Free 12 GB)

def full_error(text="ORA-12954: The request exceeds the maximum allowed database size of 12 GB."):
    return oracledb.DatabaseError(text)


@pytest.mark.oracle26ai
@pytest.mark.parametrize("text", ["ORA-12954: The request exceeds the maximum allowed database size of 12 GB.",
                                  "ORA-20000: Oracle Text error:\nDRG-50857: oracle error\nORA-12954: limit"])
def test_ora_12954_marks_the_document_failed_with_a_clear_message(admin_client, inline_worker, db, monkeypatch, text):
    monkeypatch.setattr(oracle_documents, "_insert_chunks", lambda *a, **k: (_ for _ in ()).throw(full_error(text)))
    admin_client.post("/api/documents/upload", files=files("big.txt"))
    row = db.documents()["big.txt"]
    assert row["status"] == "FAILED" and row["error_message"] == MESSAGE_FULL
    assert db.count("document_chunks") == 0                                      # nothing half-saved
    assert admin_client.get("/api/documents").json()[0]["error_message"] == MESSAGE_FULL


@pytest.mark.oracle26ai
def test_another_oracle_error_keeps_its_own_message(admin_client, inline_worker, db, monkeypatch):
    monkeypatch.setattr(oracle_documents, "_insert_chunks", lambda *a, **k: (_ for _ in ()).throw(oracledb.DatabaseError("ORA-01653: unable to extend table")))
    admin_client.post("/api/documents/upload", files=files("x.txt"))
    assert db.documents()["x.txt"]["error_message"].startswith("DatabaseError: ORA-01653")


@pytest.mark.oracle26ai
def test_upload_is_rejected_at_once_when_even_the_first_row_does_not_fit(admin_client, user_client, inline_worker, monkeypatch):
    monkeypatch.setattr(oracle_documents, "_insert_document", lambda *a, **k: (_ for _ in ()).throw(full_error()))
    assert admin_client.post("/api/documents/upload", files=files("a.txt")).json()["rejected"][0]["reason"] == MESSAGE_FULL
    assert user_client.post("/api/my/documents", files=files("b.txt")).json()["rejected"][0]["reason"] == MESSAGE_FULL


def test_another_database_error_keeps_its_own_message(admin_client, inline_worker, db, monkeypatch):
    import psycopg

    from backend.storage.postgres import documents as postgres_documents
    monkeypatch.setattr(postgres_documents, "_insert_chunks",
                        lambda *a, **k: (_ for _ in ()).throw(psycopg.errors.DiskFull("could not extend file")))
    admin_client.post("/api/documents/upload", files=files("x.txt"))
    row = db.documents()["x.txt"]
    assert row["status"] == "FAILED" and row["error_message"].startswith("DiskFull: could not extend file")
    assert db.count("document_chunks") == 0                                          # nothing half-saved


# ------------------------------------------------------------------ users' own documents

def test_a_user_uploads_lists_and_deletes_a_document(make_user, login, inline_worker, db, audit_events):
    person = make_user("e1001")
    client = login(person)
    r = client.post("/api/my/documents", files=files("notes.txt"))
    assert r.json()["accepted"][0]["file_name"] == "notes.txt" and r.json()["expires_in_days"] == 5
    row = db.documents()["notes.txt"]
    assert (row["source_type"], row["owner_user"], row["status"]) == ("USER_UPLOAD", "e1001", "READY")
    stored = Path(settings.user_uploads_dir) / "e1001" / "notes.txt"
    assert stored.is_file()                                                       # kept in the user's own folder
    item = client.get("/api/my/documents").json()[0]
    assert item["file_name"] == "notes.txt" and item["status"] == "READY" and item["expires_at"].endswith("Z")
    expires = row["doc_id"] and storage().documents.get_own(row["doc_id"], "e1001")
    assert expires["file_name"] == "notes.txt"
    r = client.delete(f"/api/my/documents/{row['doc_id']}")
    assert r.json() == {"deleted": True, "file_removed": True} and not stored.exists()
    assert db.count("documents") == 0 and db.count("document_chunks") == 0
    assert client.delete(f"/api/my/documents/{row['doc_id']}").status_code == 404
    assert [e["action"] for e in audit_events() if e["action"].startswith("DOC_")] == ["DOC_DELETE", "DOC_UPLOAD"]


def test_a_user_replaces_a_document_with_a_new_version(make_user, login, inline_worker, db):
    client = login(make_user("e1001"))
    client.post("/api/my/documents", files=files("notes.txt"))
    client.post("/api/my/documents", files=files("notes.txt", TEXT + b" Version two."))      # same name replaces
    assert list(db.documents()) == ["notes.txt"]
    doc_id = db.documents()["notes.txt"]["doc_id"]
    r = client.put(f"/api/my/documents/{doc_id}", files=[("file", ("notes_v3.txt", TEXT + b" Version three.", "text/plain"))])
    assert r.json()["replaced"] is True and r.json()["file_name"] == "notes_v3.txt"
    assert list(db.documents()) == ["notes_v3.txt"]                                         # the old document is gone ...
    folder = Path(settings.user_uploads_dir) / "e1001"
    assert [p.name for p in folder.iterdir()] == ["notes_v3.txt"]                           # ... and its file too
    assert client.put("/api/my/documents/987654", files=[("file", ("x.txt", TEXT, "text/plain"))]).status_code == 404


def test_nobody_touches_another_users_documents(make_user, login, inline_worker, db):
    owner, other = login(make_user("e1001")), login(make_user("e1002"))
    owner.post("/api/my/documents", files=files("secret.txt"))
    doc_id = db.documents()["secret.txt"]["doc_id"]
    assert other.get("/api/my/documents").json() == []
    assert other.delete(f"/api/my/documents/{doc_id}").status_code == 404
    assert other.put(f"/api/my/documents/{doc_id}", files=[("file", ("secret.txt", TEXT, "text/plain"))]).status_code == 404
    assert "secret.txt" in db.documents()


def test_users_upload_rules_are_the_same_as_for_the_knowledge_base(make_user, login, inline_worker, monkeypatch):
    client = login(make_user("e1001"))
    r = client.post("/api/my/documents", files=[("files", ("a.exe", b"MZ", "x/y")), ("files", ("e.txt", b"", "text/plain"))]).json()
    assert len(r["rejected"]) == 2 and r["accepted"] == []


def test_an_expired_document_is_not_searched_and_the_daily_job_removes_it(make_user, login, inline_worker, db, monkeypatch):
    from backend.features.search.search import search_by_mode
    client = login(make_user("e1001"))
    monkeypatch.setattr(settings, "user_upload_days", -1)                        # expires at once
    client.post("/api/my/documents", files=files("old.txt"))
    monkeypatch.setattr(settings, "user_upload_days", 5)
    client.post("/api/my/documents", files=files("fresh.txt", b"Fresh document about scaffolding rules. " * 20))
    hits = {h["file_name"] for h in search_by_mode("ladders inspected", 10, "hybrid", "e1001")}
    assert "old.txt" not in hits                                                  # never used, even before the cleanup
    old = Path(settings.user_uploads_dir) / "e1001" / "old.txt"
    assert old.exists()
    assert user_files.remove_expired_uploads() == 1
    assert list(db.documents()) == ["fresh.txt"] and not old.exists()
    assert (Path(settings.user_uploads_dir) / "e1001" / "fresh.txt").exists()
    assert user_files.remove_expired_uploads() == 0


def test_a_shared_file_is_kept_while_another_document_uses_it(tmp_path, make_user, index_text):
    index_text("one.txt", "Shared text. " * 40, owner="e1001")
    path = str((tmp_path / "files" / "one.txt").resolve())
    assert user_files.remove_user_file(path) is False                            # outside USER_UPLOADS_DIR: never deleted
    assert Path(path).exists()
