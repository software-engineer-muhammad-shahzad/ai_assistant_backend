"""The paperclip: attaching one of the user's own uploads to a chat, the upload status, and the attached file in a reopened chat.
(Where the chatbot searches is the "Search in" selection: see test_sources.py.)"""
from __future__ import annotations

import json
from datetime import timedelta

import pytest

from backend.core.timeutil import utcnow

CERT = ("Calibration certificate CAL-GD-2026-0457. Serial number GD4-77213. Next calibration due 10 January 2027. " * 4)


def ask(client, message, **extra):
    r = client.post("/api/chat", json={"message": message, **extra})
    assert r.status_code == 200, r.text
    return [json.loads(line) for line in r.text.splitlines() if line.strip()]


def kind(events, name):
    return [e for e in events if e["type"] == name]


@pytest.fixture
def world(index_text, user_client):
    index_text("noise_handbook.txt", "The safety handbook says hearing protection is required. " * 4)
    index_text("gas_cert.txt", CERT, owner="e1001")
    index_text("secret_of_e1002.txt", "Private to e1002. " * 8, owner="e1002")


def test_the_attached_file_is_saved_with_the_chat_and_restored(user_client, world, fake_llm):
    fake_llm.say("ok")
    first = ask(user_client, "what is in this document", attached_file_name="gas_cert.txt")
    session = kind(first, "session")[0]
    assert session["attached"] == {"file_name": "gas_cert.txt", "state": "ready", "error": None}
    chat = user_client.get(f"/api/chats/{session['session_id']}").json()
    assert chat["attached"]["file_name"] == "gas_cert.txt" and chat["attached"]["state"] == "ready"


def test_attach_and_detach_endpoints(user_client, world, fake_llm):
    fake_llm.say("ok")
    sid = kind(ask(user_client, "hello there near"), "session")[0]["session_id"]
    assert user_client.get(f"/api/chats/{sid}").json()["attached"] is None
    r = user_client.put(f"/api/chats/{sid}/attachment", json={"file_name": "gas_cert.txt"})
    assert r.status_code == 200 and r.json()["attached"]["state"] == "ready"
    assert user_client.put(f"/api/chats/{sid}/attachment", json={"file_name": "secret_of_e1002.txt"}).status_code == 422
    assert user_client.put(f"/api/chats/{sid}/attachment", json={"file_name": "noise_handbook.txt"}).status_code == 422   # not an upload
    assert user_client.put("/api/chats/999999/attachment", json={"file_name": "gas_cert.txt"}).status_code == 404
    assert user_client.delete(f"/api/chats/{sid}/attachment").status_code == 204
    assert user_client.get(f"/api/chats/{sid}").json()["attached"] is None


def test_another_users_file_cannot_be_attached_in_a_chat_request(user_client, world):
    r = user_client.post("/api/chat", json={"message": "what is in this document", "attached_file_name": "secret_of_e1002.txt"})
    assert r.status_code == 422


def test_an_expired_attachment_is_reported(user_client, index_text, fake_llm, db):
    index_text("old.txt", CERT, owner="e1001", expires_at=utcnow() + timedelta(days=1))
    fake_llm.say("ok")
    sid = kind(ask(user_client, "what is in this document", attached_file_name="old.txt"), "session")[0]["session_id"]
    db.execute("UPDATE pt_documents SET expires_at = :t WHERE file_name = 'old.txt'", {"t": utcnow() - timedelta(days=1)})
    assert user_client.get(f"/api/chats/{sid}").json()["attached"]["state"] == "expired"


def test_the_upload_status_endpoint_shows_the_progress_and_the_document_id(user_client, index_text, db):
    index_text("p.txt", CERT, owner="e1001")
    status = user_client.get("/api/my/documents/status?file_name=p.txt").json()
    assert status["state"] == "ready" and status["doc_id"] == db.documents()["p.txt"]["doc_id"]
    db.execute("UPDATE pt_documents SET status = 'PENDING' WHERE file_name = 'p.txt'")
    assert user_client.get("/api/my/documents/status?file_name=p.txt").json()["state"] == "reading"
    assert user_client.get("/api/my/documents/status?file_name=nothing.txt").status_code == 404
