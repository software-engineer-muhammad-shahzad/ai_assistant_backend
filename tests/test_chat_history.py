"""Saved chats: created on the first question, saved per user, listed / opened / renamed / deleted, used as the
conversation history, and cleaned up by the daily job."""
from __future__ import annotations

import json
from datetime import timedelta

import pytest

from backend.core.config import settings
from backend.core.timeutil import utcnow
from backend.features.chat import history as chat_history
from backend.features.system import maintenance

QUESTION = "near miss corrective action"
NEAR_MISS = "A near miss is an unplanned event that did not cause injury. The corrective action must be recorded. " * 3
BLOCK = "\n<followups>\nWho signed it?\nWhere is it kept?\n</followups>"


@pytest.fixture
def docs(index_text):
    index_text("near_miss.txt", NEAR_MISS)


def ask(client, message=QUESTION, session_id=None):
    body = {"message": message}
    if session_id is not None:
        body["session_id"] = session_id
    r = client.post("/api/chat", json=body)
    assert r.status_code == 200, r.text
    return [e for e in (json.loads(line) for line in r.text.splitlines() if line.strip()) if e["type"] != "scope"]


def session_of(events):
    return events[0]["session_id"]


# ------------------------------------------------------------------ saving

def test_the_first_question_creates_a_chat_and_saves_both_messages(user_client, docs, fake_llm):
    fake_llm.say("Record the corrective action." + BLOCK)
    events = ask(user_client)
    assert events[0]["type"] == "session" and events[0]["title"] == QUESTION
    chat = user_client.get(f"/api/chats/{session_of(events)}").json()
    assert chat["title"] == QUESTION and [m["role"] for m in chat["messages"]] == ["user", "assistant"]
    question, answer = chat["messages"]
    assert question["content"] == QUESTION and answer["content"] == "Record the corrective action."
    assert answer["followups"] == ["Who signed it?", "Where is it kept?"] and answer["answer_found"] is True
    assert answer["model"] == settings.chat_model and answer["other_sources"] == []
    assert answer["sources"][0]["file_name"] == "near_miss.txt" and answer["sources"][0]["text"]


def test_the_saved_answer_has_no_thinking_and_no_followups_block(user_client, docs, fake_llm):
    fake_llm.say({"content": "Strap it." + BLOCK, "thinking": "SECRET reasoning"})
    saved = user_client.get(f"/api/chats/{session_of(ask(user_client))}").json()
    text = json.dumps(saved)
    assert "SECRET" not in text and "followups>" not in text and saved["messages"][1]["content"] == "Strap it."


def test_questions_written_as_plain_text_are_not_saved_in_the_answer(user_client, docs, fake_llm):
    fake_llm.say("Yes, it is a near miss.\n\nWho signed it?\nWhere is it kept?")
    saved = user_client.get(f"/api/chats/{session_of(ask(user_client))}").json()
    answer = saved["messages"][1]
    assert answer["content"] == "Yes, it is a near miss." and answer["followups"] == ["Who signed it?", "Where is it kept?"]


def test_a_long_first_question_gives_a_title_of_about_60_characters(user_client, docs, fake_llm):
    fake_llm.say("ok")
    events = ask(user_client, "near miss corrective action " * 10)
    assert 55 <= len(events[0]["title"]) <= 62 and events[0]["title"].endswith("…")
    assert chat_history.title_for("  hello \n  world ") == "hello world"


def test_a_second_question_joins_the_same_chat(user_client, docs, fake_llm):
    fake_llm.say("first answer", "second answer")
    sid = session_of(ask(user_client))
    again = ask(user_client, "near miss corrective action who signed", sid)
    assert again[0]["session_id"] == sid
    chat = user_client.get(f"/api/chats/{sid}").json()
    assert [m["content"] for m in chat["messages"]] == [QUESTION, "first answer", "near miss corrective action who signed", "second answer"]
    assert chat["title"] == QUESTION                                                 # the title stays


def test_an_urdu_question_saves_the_english_search_query(user_client, docs, fake_llm):
    fake_llm.say("near miss corrective action", "Answer.")
    saved = user_client.get(f"/api/chats/{session_of(ask(user_client, 'نیر مس کی corrective action کیا ہے؟'))}").json()
    assert saved["messages"][0]["search_query"] == "near miss corrective action"
    assert saved["messages"][1]["search_query"] is None


def test_no_documents_found_is_saved_as_not_found(user_client, fake_llm):
    saved = user_client.get(f"/api/chats/{session_of(ask(user_client, 'zzzz qqqq xxxx'))}").json()
    assert saved["messages"][1]["answer_found"] is False and saved["messages"][1]["sources"] == []


def test_a_failed_answer_still_saves_the_question(user_client, docs, fake_llm):
    fake_llm.say(RuntimeError("model crashed"))
    events = ask(user_client)
    saved = user_client.get(f"/api/chats/{session_of(events)}").json()
    assert events[-1]["type"] == "error" and [m["role"] for m in saved["messages"]] == ["user"]


# ------------------------------------------------------------------ the conversation sent to the model

def test_the_history_comes_from_the_saved_messages_not_from_the_browser(user_client, docs, fake_llm):
    fake_llm.say("first answer", "second answer")
    sid = session_of(ask(user_client))
    r = user_client.post("/api/chat", json={"message": "near miss corrective action and then", "session_id": sid,
                                            "history": [{"role": "user", "content": "FORGED history"}]})
    assert r.status_code == 200
    sent = "\n".join(m["content"] for m in fake_llm.calls[-1]["messages"])
    assert QUESTION in sent and "first answer" in sent and "FORGED" not in sent


def test_only_the_last_six_saved_messages_are_sent(user_client, docs, fake_llm):
    fake_llm.say(*[f"answer {i}" for i in range(5)], "last")
    sid = session_of(ask(user_client, "near miss corrective action question 0"))
    for i in range(1, 5):
        ask(user_client, f"near miss corrective action question {i}", sid)
    ask(user_client, "near miss corrective action final", sid)
    middle = fake_llm.calls[-1]["messages"][1:-1]                                     # between the system message and the question
    assert len(middle) == chat_history.HISTORY_MESSAGES == 6
    assert middle[-1]["content"] == "answer 4" and "near miss corrective action question 0" not in str(middle)


# ------------------------------------------------------------------ the list, open, rename, delete

def test_the_list_is_newest_first_with_pagination(user_client, docs, fake_llm):
    fake_llm.say(*["ok"] * 4)
    ids = [session_of(ask(user_client, f"near miss corrective action number {n}")) for n in range(3)]
    body = user_client.get("/api/chats").json()
    assert body["total"] == 3 and [c["id"] for c in body["items"]] == ids[::-1]
    page = user_client.get("/api/chats?page=2&page_size=2").json()
    assert [c["id"] for c in page["items"]] == [ids[0]] and page["total"] == 3
    ask(user_client, "near miss corrective action again", ids[0])
    assert user_client.get("/api/chats").json()["items"][0]["id"] == ids[0]           # an update moves it to the top
    assert user_client.get("/api/chats?page=0").status_code == 422


def test_a_user_sees_only_their_own_chats(user_client, make_user, login, docs, fake_llm):
    fake_llm.say("mine", "theirs")
    mine = session_of(ask(user_client))
    other = login(make_user("e1002"))
    theirs = session_of(ask(other, "near miss corrective action again"))
    assert [c["id"] for c in user_client.get("/api/chats").json()["items"]] == [mine]
    assert [c["id"] for c in other.get("/api/chats").json()["items"]] == [theirs]
    assert other.get(f"/api/chats/{mine}").status_code == 404
    assert other.patch(f"/api/chats/{mine}", json={"title": "mine now"}).status_code == 404
    assert other.delete(f"/api/chats/{mine}").status_code == 404
    assert other.post("/api/chat", json={"message": QUESTION, "session_id": mine}).status_code == 404
    assert user_client.get(f"/api/chats/{mine}").json()["title"] == QUESTION         # nothing changed
    assert len(user_client.get(f"/api/chats/{mine}").json()["messages"]) == 2


def test_even_an_administrator_cannot_open_another_users_chat(user_client, admin_client, docs, fake_llm):
    fake_llm.say("mine")
    mine = session_of(ask(user_client))
    assert admin_client.get(f"/api/chats/{mine}").status_code == 404


def test_rename(user_client, docs, fake_llm):
    fake_llm.say("ok")
    sid = session_of(ask(user_client))
    assert user_client.patch(f"/api/chats/{sid}", json={"title": "  Forklift   near miss "}).json()["title"] == "Forklift near miss"
    assert user_client.get("/api/chats").json()["items"][0]["title"] == "Forklift near miss"
    assert user_client.patch(f"/api/chats/{sid}", json={"title": "   "}).status_code == 422
    assert user_client.patch(f"/api/chats/{sid}", json={"title": "x" * 201}).status_code == 422
    assert user_client.patch("/api/chats/999999", json={"title": "x"}).status_code == 404


def test_delete_is_soft_and_hides_the_chat(user_client, docs, fake_llm, db):
    fake_llm.say("ok")
    sid = session_of(ask(user_client))
    assert user_client.delete(f"/api/chats/{sid}").status_code == 204
    assert user_client.get("/api/chats").json()["total"] == 0 and user_client.get(f"/api/chats/{sid}").status_code == 404
    assert user_client.delete(f"/api/chats/{sid}").status_code == 404
    assert user_client.post("/api/chat", json={"message": QUESTION, "session_id": sid}).status_code == 404
    assert db.count("pt_chat_sessions") == 1 and db.count("pt_chat_messages") == 2   # still stored until the daily clean-up


def test_the_chat_routes_need_a_login(anon):
    assert anon.get("/api/chats").status_code == 401 and anon.get("/api/chats/1").status_code == 401
    assert anon.patch("/api/chats/1", json={"title": "x"}).status_code == 401 and anon.delete("/api/chats/1").status_code == 401


# ------------------------------------------------------------------ no automatic deletion

def test_the_daily_job_never_deletes_chats(user_client, docs, fake_llm, db, monkeypatch):
    fake_llm.say("a", "b")
    old, deleted = (session_of(ask(user_client, f"near miss corrective action {n}")) for n in range(2))
    user_client.delete(f"/api/chats/{deleted}")
    db.execute("UPDATE pt_chat_sessions SET updated_at = :t WHERE session_id = :s", {"t": utcnow() - timedelta(days=900), "s": old})
    monkeypatch.setattr(maintenance.user_files, "remove_expired_uploads", lambda: 0)
    maintenance.run_once()
    assert db.count("pt_chat_sessions") == 2 and db.count("pt_chat_messages") == 4     # old and soft-deleted chats stay
    assert not hasattr(chat_history, "purge_old")


# ------------------------------------------------------------------ sources are saved as references only

def test_saved_sources_are_references_and_the_passage_is_read_from_the_document(user_client, docs, fake_llm, db):
    fake_llm.say("Record it.")
    sid = session_of(ask(user_client))
    from backend.storage import storage
    saved = storage().chats.messages(sid)[1]["used_sources"]
    assert set(saved[0]) == {"doc_id", "chunk_id", "file_name", "page_number"} and saved[0]["file_name"] == "near_miss.txt"
    shown = user_client.get(f"/api/chats/{sid}").json()["messages"][1]["sources"][0]
    assert "near miss" in shown["text"].lower() and shown["file_name"] == "near_miss.txt"      # the text comes from the chunk
    db.execute("DELETE FROM pt_document_chunks WHERE chunk_id > 0")
    gone = user_client.get(f"/api/chats/{sid}").json()["messages"][1]["sources"][0]
    assert gone["text"] == "" and gone["file_name"] == "near_miss.txt"                        # the chunk was removed: no text, no crash


def test_the_question_is_not_copied_into_the_audit_row(user_client, docs, fake_llm, db):
    fake_llm.say("ok")
    ask(user_client)
    from backend.storage.oracle.connection import get_connection
    conn = get_connection()
    try:
        cur = conn.cursor()
        cur.execute("SELECT details FROM pt_audit_log WHERE action = 'CHAT_QUESTION'")
        raw = cur.fetchone()[0]
    finally:
        conn.close()
    stored = json.loads(raw) if isinstance(raw, str) else raw
    assert QUESTION not in json.dumps(stored) and set(stored) >= {"session_id", "message_id", "question_length", "response_ms"}
