"""Chat attachments: marked with their origin, own expiry, shown in My Uploads, deleted with the chat (but not by the
chip's X), removed by the daily job, and written to the audit log."""
from __future__ import annotations

import json
from datetime import timedelta
from pathlib import Path

import pytest

from backend.core.config import settings
from backend.core.timeutil import utcnow
from backend.features.chat import history as chat_history
from backend.features.documents import user_files

CERT = ("Calibration certificate CAL-GD-2026-0457. Serial number GD4-77213. Next calibration due 10 January 2027. " * 6).encode()


def upload(client, name="cert.txt", origin=None, data=CERT):
    url = "/api/my/documents" + (f"?origin={origin}" if origin else "")
    r = client.post(url, files=[("files", (name, data, "text/plain"))])
    assert r.status_code == 200, r.text
    return r.json()


def ask(client, message="what is in this document", **extra):
    r = client.post("/api/chat", json={"message": message, **extra})
    assert r.status_code == 200, r.text
    return [json.loads(line) for line in r.text.splitlines() if line.strip()]


def session_of(events):
    return next(e for e in events if e["type"] == "session")["session_id"]


def doc(db, name):
    return db.documents()[name]


def stored(name, employee="e1001"):
    return Path(settings.user_uploads_dir) / employee / name


@pytest.fixture
def client(make_user, login, inline_worker):
    return login(make_user("e1001"))


# ------------------------------------------------------------------ origin and expiry

def test_a_chat_attachment_is_marked_chat_and_a_my_uploads_file_is_marked_uploads(client, db, audit_events):
    assert upload(client, "from_chat.txt", "CHAT")["origin"] == "CHAT"
    assert upload(client, "from_tab.txt")["origin"] == "UPLOADS"
    mine = {d["file_name"]: d for d in client.get("/api/my/documents").json()["items"]}
    assert (mine["from_chat.txt"]["origin"], mine["from_tab.txt"]["origin"]) == ("CHAT", "UPLOADS")
    assert mine["from_chat.txt"]["status"] == "READY"                                    # the origin survives the indexing
    assert upload(client, "x.txt", "chat")["origin"] == "CHAT"                           # not case sensitive
    assert client.post("/api/my/documents?origin=ELSEWHERE", files=[("files", ("y.txt", CERT, "text/plain"))]).status_code == 422
    uploads = [e for e in audit_events("DOC_UPLOAD") if e["details"]["file_name"] in ("from_chat.txt", "from_tab.txt")]
    assert {e["details"]["file_name"]: e["details"]["origin"] for e in uploads} == {"from_chat.txt": "CHAT", "from_tab.txt": "UPLOADS"}


def test_chat_attachments_and_my_uploads_have_their_own_expiry_days(client, monkeypatch):
    monkeypatch.setattr(settings, "chat_attachment_days", 2)
    monkeypatch.setattr(settings, "user_upload_days", 9)
    chat_reply, tab_reply = upload(client, "c.txt", "CHAT"), upload(client, "t.txt")
    assert chat_reply["expires_in_days"] == 2 and tab_reply["expires_in_days"] == 9
    mine = {d["file_name"]: d for d in client.get("/api/my/documents").json()["items"]}
    from datetime import datetime
    days = {n: (datetime.fromisoformat(d["expires_at"].rstrip("Z")) - utcnow()).total_seconds() / 86400 for n, d in mine.items()}
    assert 1.9 < days["c.txt"] < 2.01 and 8.9 < days["t.txt"] < 9.01


def test_the_default_for_chat_attachments_is_five_days():
    assert settings.chat_attachment_days == 5 and settings.user_upload_days == 5


def test_knowledge_documents_never_expire(index_text, db):
    index_text("handbook.txt", CERT.decode())
    assert doc(db, "handbook.txt")["source_type"] == "KNOWLEDGE" and user_files.remove_expired_uploads() == 0
    assert "handbook.txt" in db.documents()


def test_a_replaced_file_keeps_its_origin(client, db):
    upload(client, "cert.txt", "CHAT")
    upload(client, "cert.txt", "CHAT", CERT + b" Version two.")
    assert [d["origin"] for d in client.get("/api/my/documents").json()["items"]] == ["CHAT"]
    row = client.get("/api/my/documents").json()["items"][0]
    r = client.put(f"/api/my/documents/{row['doc_id']}", files=[("file", ("cert.txt", CERT + b" Three.", "text/plain"))])
    assert r.status_code == 200 and client.get("/api/my/documents").json()["items"][0]["origin"] == "CHAT"


# ------------------------------------------------------------------ My Uploads shows them

def test_my_uploads_lists_a_chat_attachment_with_its_chat(client, fake_llm):
    upload(client, "cert.txt", "CHAT")
    fake_llm.say("ok")
    sid = session_of(ask(client, "what is in this document", attached_file_name="cert.txt"))
    item = client.get("/api/my/documents").json()["items"][0]
    assert item["origin"] == "CHAT" and item["chat_session_id"] == sid and item["expires_at"].endswith("Z")
    assert item["chat_title"] == "what is in this document"
    client.delete(f"/api/chats/{sid}")                                                   # the link goes when the chat is deleted


def test_a_file_not_yet_used_in_a_chat_has_no_chat_link(client):
    upload(client, "cert.txt", "CHAT")
    item = client.get("/api/my/documents").json()["items"][0]
    assert item["origin"] == "CHAT" and item["chat_session_id"] is None and item["chat_title"] is None


def test_a_user_can_delete_a_chat_attachment_in_my_uploads_at_any_time(client, fake_llm, db, audit_events):
    upload(client, "cert.txt", "CHAT")
    fake_llm.say("ok")
    sid = session_of(ask(client, "what is in this document", attached_file_name="cert.txt"))
    row = doc(db, "cert.txt")
    assert client.delete(f"/api/my/documents/{row['doc_id']}").json()["deleted"] is True
    assert "cert.txt" not in db.documents() and not stored("cert.txt").exists()
    deleted = audit_events("DOC_DELETE")[0]["details"]
    assert (deleted["reason"], deleted["origin"], deleted["file_name"]) == ("user", "CHAT", "cert.txt")
    assert client.get(f"/api/chats/{sid}").json()["attached"] == {"file_name": "cert.txt", "state": "expired", "error": None}


# ------------------------------------------------------------------ the X on the chip

def test_removing_the_chip_only_detaches_the_file(client, fake_llm, db):
    upload(client, "cert.txt", "CHAT")
    fake_llm.say("ok")
    sid = session_of(ask(client, "what is in this document", attached_file_name="cert.txt"))
    assert client.delete(f"/api/chats/{sid}/attachment").status_code == 204
    assert client.get(f"/api/chats/{sid}").json()["attached"] is None
    assert "cert.txt" in db.documents() and stored("cert.txt").is_file()                  # the file is still there
    assert client.get("/api/my/documents").json()["items"][0]["file_name"] == "cert.txt"


# ------------------------------------------------------------------ deleting a chat

def test_the_dialog_lists_the_files_that_go_with_the_chat(client, fake_llm):
    upload(client, "cert.txt", "CHAT")
    fake_llm.say("ok")
    sid = session_of(ask(client, "what is in this document", attached_file_name="cert.txt"))
    assert client.get(f"/api/chats/{sid}/files").json() == {"files": ["cert.txt"]}
    empty = session_of(ask(client, "hello there"))
    fake_llm.say("fine")
    assert client.get(f"/api/chats/{empty}/files").json() == {"files": []}
    assert client.get("/api/chats/999999/files").status_code == 404


def test_deleting_a_chat_also_deletes_its_attached_file(client, fake_llm, db, audit_events):
    upload(client, "cert.txt", "CHAT")
    fake_llm.say("ok")
    sid = session_of(ask(client, "what is in this document", attached_file_name="cert.txt"))
    assert client.delete(f"/api/chats/{sid}").status_code == 204
    assert "cert.txt" not in db.documents() and not stored("cert.txt").exists()
    assert db.count("document_chunks") == 0                                           # chunks and vectors too
    event = audit_events("DOC_DELETE")[0]
    assert event["details"]["reason"] == "chat deleted" and event["details"]["origin"] == "CHAT" and event["username"] == "e1001"


def test_a_file_that_another_chat_still_has_attached_is_kept(client, fake_llm, db):
    upload(client, "cert.txt", "CHAT")
    fake_llm.say("one", "two")
    first = session_of(ask(client, "what is in this document", attached_file_name="cert.txt"))
    second = session_of(ask(client, "and in this file", attached_file_name="cert.txt"))
    assert client.get(f"/api/chats/{first}/files").json() == {"files": []}
    client.delete(f"/api/chats/{first}")
    assert "cert.txt" in db.documents() and stored("cert.txt").is_file()
    assert client.get(f"/api/chats/{second}/files").json() == {"files": ["cert.txt"]}
    client.delete(f"/api/chats/{second}")
    assert "cert.txt" not in db.documents()                                              # the last chat takes it with it


def test_a_my_uploads_file_attached_to_a_chat_is_never_deleted_with_the_chat(client, fake_llm, db):
    upload(client, "report.txt")                                                          # the My Uploads tab
    fake_llm.say("ok")
    sid = session_of(ask(client, "what is in this document", attached_file_name="report.txt"))
    assert client.get(f"/api/chats/{sid}/files").json() == {"files": []}
    client.delete(f"/api/chats/{sid}")
    assert "report.txt" in db.documents()


def test_another_users_chat_and_files_are_untouched(client, make_user, login, fake_llm, db):
    other = login(make_user("e1002"))
    upload(other, "cert.txt", "CHAT")
    upload(client, "cert.txt", "CHAT")
    fake_llm.say("ok")
    sid = session_of(ask(client, "what is in this document", attached_file_name="cert.txt"))
    client.delete(f"/api/chats/{sid}")
    assert [d["file_name"] for d in other.get("/api/my/documents").json()["items"]] == ["cert.txt"] and stored("cert.txt", "e1002").is_file()
    assert other.get(f"/api/chats/{sid}/files").status_code == 404


# ------------------------------------------------------------------ expired or deleted attachment in a chat

def test_an_expired_attachment_shows_as_expired_and_can_no_longer_be_selected(client, fake_llm, db):
    upload(client, "cert.txt", "CHAT")
    fake_llm.say("ok")
    doc_id = doc(db, "cert.txt")["doc_id"]
    selection = {"knowledge": {"mode": "none", "doc_ids": []}, "my_uploads": {"mode": "selected", "doc_ids": [doc_id]}, "records": False}
    sid = session_of(ask(client, "what is in this document", attached_file_name="cert.txt", sources=selection))
    db.execute("UPDATE documents SET expires_at = %(t)s WHERE file_name = 'cert.txt'", {"t": utcnow() - timedelta(minutes=1)})
    chat = client.get(f"/api/chats/{sid}").json()
    assert chat["attached"]["state"] == "expired" and chat_history.attachment_state("e1001", "cert.txt")["state"] == "expired"
    assert chat["sources"]["my_uploads"]["mode"] == "none" and chat["sources_dropped"] == 1      # no longer in the selection
    r = client.post("/api/chat", json={"message": "summarize this document", "session_id": sid})  # the saved selection is stale
    assert r.status_code == 422 and "not available" in r.json()["detail"]
    ok = ask(client, "summarize this document", session_id=sid, sources={**selection, "my_uploads": {"mode": "none", "doc_ids": []},
                                                                      "knowledge": {"mode": "all", "doc_ids": []}})
    assert any(e["type"] == "done" for e in ok)


# ------------------------------------------------------------------ the daily job

def test_the_daily_job_deletes_expired_attachments_completely(client, fake_llm, db, audit_events):
    upload(client, "old_chat.txt", "CHAT")
    upload(client, "old_tab.txt")
    upload(client, "fresh_chat.txt", "CHAT")
    db.execute("UPDATE documents SET expires_at = %(t)s WHERE file_name IN ('old_chat.txt', 'old_tab.txt')",
               {"t": utcnow() - timedelta(minutes=1)})
    assert user_files.remove_expired_uploads() == 2
    assert set(db.documents()) == {"fresh_chat.txt"}
    assert not stored("old_chat.txt").exists() and not stored("old_tab.txt").exists() and stored("fresh_chat.txt").is_file()
    assert db.count("document_chunks") > 0 and all(
        r for r in [db.documents()["fresh_chat.txt"]["chunk_count"]])                     # only the fresh file's chunks are left
    events = {e["details"]["file_name"]: e for e in audit_events("DOC_DELETE")}
    assert events["old_chat.txt"]["details"]["reason"] == "expired" and events["old_chat.txt"]["details"]["origin"] == "CHAT"
    assert events["old_tab.txt"]["details"]["origin"] == "UPLOADS" and events["old_tab.txt"]["username"] == "system"
    assert user_files.remove_expired_uploads() == 0


def test_the_maintenance_job_runs_the_attachment_clean_up():
    from backend.features.system import maintenance
    assert maintenance.user_files.remove_expired_uploads is user_files.remove_expired_uploads
