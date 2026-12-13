"""Thumbs up / down on answers: owner only, change / remove, the snapshot, the admin pages, the test-set export."""
import json
from pathlib import Path

import pytest

from backend.core.config import settings
from backend.features.feedback import service
from backend.storage import storage
from backend.storage.postgres.connection import transaction

QUESTION = "near miss corrective action"


@pytest.fixture
def docs(index_text):
    index_text("near_miss.txt", "Near miss reporting: every near miss needs a corrective action. Record it in the log.")


def ask(client, question=QUESTION, session_id=None):
    r = client.post("/api/chat", json={"message": question, **({"session_id": session_id} if session_id else {})})
    events = [json.loads(line) for line in r.text.splitlines() if line]
    sid = events[0]["session_id"]
    mid = next(e["message_id"] for e in events if e["type"] == "saved")
    return sid, mid


@pytest.fixture
def answered(user_client, docs, fake_llm):
    fake_llm.say("Record a corrective action.")
    return ask(user_client)


def url(sid, mid):
    return f"/api/chats/{sid}/messages/{mid}/feedback"


def audit_actions():
    with transaction() as conn:
        return [r[0] for r in conn.execute("SELECT action FROM audit_log WHERE action LIKE 'FEEDBACK%' ORDER BY audit_id").fetchall()]


def rows():
    with transaction() as conn:
        return int(conn.execute("SELECT COUNT(*) FROM answer_feedback").fetchone()[0])


# ------------------------------------------------------------------ giving, changing, removing

def test_a_rating_is_saved_changed_shown_again_and_removed(user_client, answered):
    sid, mid = answered
    assert user_client.put(url(sid, mid), json={"rating": "up"}).json() == {"rating": "up", "reasons": [], "comment": ""}
    body = {"rating": "down", "reasons": ["incomplete", "wrong_answer"], "comment": "  Too short.  "}
    assert user_client.put(url(sid, mid), json=body).json() == {"rating": "down", "reasons": ["wrong_answer", "incomplete"],
                                                               "comment": "Too short."}
    opened = user_client.get(f"/api/chats/{sid}").json()["messages"]
    assert opened[0]["feedback"] is None and opened[1]["feedback"]["comment"] == "Too short." and rows() == 1
    assert user_client.delete(url(sid, mid)).status_code == 204
    assert user_client.get(f"/api/chats/{sid}").json()["messages"][1]["feedback"] is None and rows() == 0
    assert audit_actions() == ["FEEDBACK_GIVEN", "FEEDBACK_CHANGED", "FEEDBACK_REMOVED"]


def test_a_thumbs_up_keeps_no_reason_or_comment(user_client, answered):
    r = user_client.put(url(*answered), json={"rating": "up", "reasons": ["other"], "comment": "x"})
    assert r.json() == {"rating": "up", "reasons": [], "comment": ""}


@pytest.mark.parametrize("body", [{"rating": "sideways"}, {"rating": "down", "reasons": ["rude"]},
                                  {"rating": "down", "comment": "x" * 501}])
def test_bad_input_is_refused(user_client, answered, body):
    assert user_client.put(url(*answered), json=body).status_code == 422


def test_only_the_owner_of_the_chat_can_rate(answered, login, make_user, admin_client):
    sid, mid = answered
    other = login(make_user("e2002"))
    for client in (other, admin_client):                      # not even an administrator
        assert client.put(url(sid, mid), json={"rating": "down"}).status_code == 404
        assert client.delete(url(sid, mid)).status_code == 404
    assert rows() == 0


def test_a_question_cannot_be_rated_and_a_deleted_chat_neither(user_client, answered):
    sid, mid = answered
    assert user_client.put(url(sid, mid - 1), json={"rating": "up"}).status_code == 404
    user_client.delete(f"/api/chats/{sid}")
    assert user_client.put(url(sid, mid), json={"rating": "up"}).status_code == 404


def test_a_not_found_answer_can_be_rated(user_client, docs, fake_llm):
    sid, mid = ask(user_client, "completely unrelated cooking recipe")
    r = user_client.put(url(sid, mid), json={"rating": "down", "reasons": ["false_not_found"]})
    assert r.status_code == 200
    assert storage().feedback.get_by_id(1)["answer_found"] is False


# ------------------------------------------------------------------ the snapshot

def test_the_snapshot_holds_what_the_admin_needs_and_outlives_the_chat(user_client, answered):
    sid, mid = answered
    with transaction() as conn:
        conn.execute("UPDATE chat_messages SET number_check = %s::jsonb WHERE message_id = %s", ('{"action": "replaced"}', mid))
    user_client.put(url(sid, mid), json={"rating": "down", "reasons": ["wrong_source"]})
    with transaction() as conn:
        conn.execute("DELETE FROM chat_sessions WHERE session_id = %s", (sid,))     # what the archive delete does
    row = storage().feedback.get_by_id(1)
    assert row["question"] == QUESTION and row["answer"] == "Record a corrective action." and row["search_query"] == QUESTION
    assert row["sources"][0]["file_name"] == "near_miss.txt" and row["sources"][0]["chunk_id"] is not None
    assert row["sources"][0]["page_number"] == 1 and row["model"] == "test-model" and row["answer_language"] == "english"
    assert row["number_check"] == {"action": "replaced"} and row["employee_no"] == "e1001" and row["department"]


def test_old_feedback_is_removed_after_the_keep_period(user_client, answered, monkeypatch):
    user_client.put(url(*answered), json={"rating": "up"})
    assert service.purge_old() == 0
    with transaction() as conn:
        conn.execute("UPDATE answer_feedback SET created_at = now() - interval '11 months'")
    assert service.purge_old() == 0                                                  # longer than the 2 months of chats
    monkeypatch.setattr(settings, "feedback_keep_months", 6)
    assert service.purge_old() == 1 and rows() == 0


# ------------------------------------------------------------------ the admin page

@pytest.fixture
def rated(user_client, answered, fake_llm):
    sid, mid = answered
    fake_llm.say("Second answer about the log.")
    _, second = ask(user_client, "near miss log", sid)
    user_client.put(url(sid, mid), json={"rating": "down", "reasons": ["incomplete"], "comment": "Short."})
    user_client.put(url(sid, second), json={"rating": "up"})
    return sid, mid


@pytest.mark.parametrize("method, path, body", [
    ("get", "/api/feedback", None), ("get", "/api/feedback/summary", None), ("get", "/api/feedback/documents", None),
    ("get", "/api/feedback/1", None), ("patch", "/api/feedback/1", {"status": "fixed"}),
    ("post", "/api/feedback/1/test-set", {}),
])
def test_the_admin_pages_are_for_administrators_only(user_client, rated, method, path, body):
    r = user_client.request(method.upper(), path, json=body)
    assert r.status_code == 403


def test_the_list_counts_filters_and_detail(admin_client, rated):
    weeks = admin_client.get("/api/feedback/summary").json()["weeks"]
    assert len(weeks) == 8 and (weeks[0]["up"], weeks[0]["down"]) == (1, 1)
    listed = admin_client.get("/api/feedback").json()
    assert listed["total"] == 1 and listed["items"][0]["question"] == QUESTION                 # only the thumbs down
    department = storage().feedback.get_by_id(1)["department_id"]
    for query, total in (("reason=incomplete", 1), ("reason=language", 0), ("document=near_miss.txt", 1),
                         ("document=other.pdf", 0), (f"department_id={department}", 1), ("department_id=999", 0),
                         ("status=open", 1), ("status=fixed", 0), ("date_from=2000-01-01", 1), ("date_to=2000-01-01", 0)):
        assert admin_client.get(f"/api/feedback?{query}").json()["total"] == total, query
    found = admin_client.get("/api/feedback/1").json()
    assert found["answer"] == "Record a corrective action." and found["comment"] == "Short." and found["sources"]
    assert admin_client.get("/api/feedback/999").status_code == 404
    documents = admin_client.get("/api/feedback/documents").json()
    assert documents == {"rated": ["near_miss.txt"], "knowledge": ["near_miss.txt"]}


def test_status_and_note_are_saved_and_audited_and_a_changed_rating_opens_it_again(admin_client, user_client, rated):
    sid, mid = rated
    saved = admin_client.patch("/api/feedback/1", json={"status": "fixed", "admin_note": "Added the page."}).json()
    assert (saved["status"], saved["admin_note"], saved["reviewed_by"]) == ("fixed", "Added the page.", "admin1")
    assert admin_client.patch("/api/feedback/1", json={}).status_code == 422
    user_client.put(url(sid, mid), json={"rating": "down", "reasons": ["other"]})
    again = admin_client.get("/api/feedback/1").json()
    assert (again["status"], again["admin_note"]) == ("open", "Added the page.")
    assert audit_actions()[-3:] == ["FEEDBACK_REVIEWED", "FEEDBACK_CHANGED", "FEEDBACK_VIEWED"]
    with transaction() as conn:
        details = str(conn.execute("SELECT details FROM audit_log WHERE action LIKE 'FEEDBACK%'").fetchall())
    assert "Short." not in details and "Added the page." not in details and QUESTION not in details


# ------------------------------------------------------------------ the test-set export

def test_add_to_test_set_writes_one_line_per_feedback(admin_client, rated):
    path = Path(settings.feedback_candidates_file)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text('{"question": "written by hand"}\n', encoding="utf-8")
    assert admin_client.post("/api/feedback/1/test-set", json={}).json() == {"file": str(path), "lines": 2}
    assert admin_client.post("/api/feedback/1/test-set", json={"document": "near_miss.txt"}).json()["lines"] == 2
    lines = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
    assert lines[0] == {"question": "written by hand"}
    assert lines[1]["question"] == QUESTION and lines[1]["expected"] == [{"doc": "near_miss.txt"}] and lines[1]["lang"] == "en"
    assert lines[1]["candidate"]["comment"] == "Short." and lines[1]["answer_facts"] == []
    assert "FEEDBACK_EXPORTED" in audit_actions()
    assert admin_client.get("/api/feedback/1").json()["exported_at"]


# ------------------------------------------------------------------ before sql 14 is run

def test_without_the_table_chats_still_open_and_rating_says_what_to_do(user_client, answered):
    sid, mid = answered
    with transaction() as conn:
        conn.execute("ALTER TABLE answer_feedback RENAME TO answer_feedback_off")
    try:
        assert user_client.get(f"/api/chats/{sid}").status_code == 200
        r = user_client.put(url(sid, mid), json={"rating": "up"})
        assert r.status_code == 503 and "14_feedback.sql" in r.json()["detail"]
        assert service.purge_old() == 0
    finally:
        with transaction() as conn:
            conn.execute("ALTER TABLE answer_feedback_off RENAME TO answer_feedback")
