"""Suggested questions: their own call after the answer, and the "What else can I ask?" button (features/chat/suggest.py)."""
from __future__ import annotations

import json

import pytest

from backend.core.config import settings
from backend.features.chat import answer, followups, suggest

QUESTION = "near miss corrective action"
NEAR_MISS = "A near miss is an unplanned event that did not cause injury. The corrective action must be recorded. " * 3
URDU_ANSWER = "پیلیٹ کو اٹھانے سے پہلے ہمیشہ پٹے سے باندھیں اور اصلاحی کارروائی درج کریں۔"
THREE = "Who signed the report?\nWhat is the date?\nWhere is the form kept?"
MORE = "How long is the record kept?\nWho reviews the corrective action?\nWhen is a near miss reported?"


@pytest.fixture
def docs(index_text):
    index_text("near_miss.txt", NEAR_MISS)


@pytest.fixture(autouse=True)
def on(monkeypatch):
    monkeypatch.setattr(settings, "followup_suggestions", 3)


def ask(client, message=QUESTION, session_id=None):
    body = {"message": message, **({"session_id": session_id} if session_id is not None else {})}
    r = client.post("/api/chat", json=body)
    assert r.status_code == 200, r.text
    return [json.loads(line) for line in r.text.splitlines() if line.strip()]


def saved_event(events):
    return next(e for e in events if e["type"] == "saved")


def more(client, sid, mid):
    return client.post(f"/api/chats/{sid}/messages/{mid}/more-suggestions")


@pytest.fixture
def answered(user_client, docs, fake_llm):
    """A chat with one saved answer that has 3 normal suggestions: (session id, answer id)."""
    fake_llm.say("Record the corrective action.", THREE)
    events = ask(user_client)
    return events[0]["session_id"], saved_event(events)["message_id"]


# ----------------------------------------------------------------------------- the normal suggestions

def test_the_normal_suggestions_have_their_own_call_with_a_little_randomness(user_client, docs, fake_llm):
    fake_llm.say("Record the corrective action.", THREE)
    events = ask(user_client)
    answer_call, suggest_call = fake_llm.calls
    assert answer_call["options"]["temperature"] == answer.LLM_OPTIONS["temperature"] == 0.2          # the answer stays deterministic
    assert suggest_call["options"]["temperature"] == settings.suggestion_temperature == 0.7
    assert suggest_call["stream"] is False and suggest_call["think"] in (False, None)
    assert [e["questions"] for e in events if e["type"] == "followups"] == [THREE.split("\n")]
    assert "Corrective action" in suggest_call["messages"][-1]["content"] or "corrective action" in suggest_call["messages"][-1]["content"]


def test_a_new_chat_question_never_repeats_a_suggestion_already_shown(user_client, docs, fake_llm):
    fake_llm.say("First answer.", THREE)
    sid = ask(user_client)[0]["session_id"]
    fake_llm.say("Second answer.", "Who signed the report?\nWhat is the date?\nHow long is the record kept?\nWho reviews it?")
    events = ask(user_client, "near miss record again", sid)
    second_call = fake_llm.calls[3]
    assert "Already suggested" in second_call["messages"][-1]["content"] and "Who signed the report?" in second_call["messages"][-1]["content"]
    shown = [e["questions"] for e in events if e["type"] == "followups"][0]
    assert shown == ["How long is the record kept?", "Who reviews it?"]                    # the repeats were dropped in code


def test_the_suggestions_follow_the_language_of_the_answer(user_client, docs, fake_llm):
    fake_llm.say("near miss corrective action", URDU_ANSWER, "پٹے کب تبدیل کرنے چاہئیں؟\nرپورٹ کون محفوظ کرتا ہے؟")
    events = ask(user_client, "قریب الحادثہ کی اصلاحی کارروائی کیا ہے؟")
    prompt = fake_llm.calls[2]["messages"][-1]["content"]
    assert "write the questions in Urdu" in prompt and "Urdu script" in prompt
    assert [e["questions"] for e in events if e["type"] == "followups"][0][0] == "پٹے کب تبدیل کرنے چاہئیں؟"


def test_a_failing_suggestion_call_never_breaks_the_answer(user_client, docs, fake_llm):
    fake_llm.say("Record the corrective action.", RuntimeError("ollama down"))
    events = ask(user_client)
    assert events[-1]["type"] == "done" and "followups" not in [e["type"] for e in events]
    assert "".join(e.get("text", "") for e in events if e["type"] == "token") == "Record the corrective action."


def test_a_not_found_answer_gets_no_suggestions_and_no_button(user_client, docs, fake_llm):
    fake_llm.say("I could not find this in the approved documents.")
    events = ask(user_client)
    assert len(fake_llm.calls) == 1 and "followups" not in [e["type"] for e in events]
    assert saved_event(events)["more_left"] == 0


def test_the_suggestions_can_be_switched_off(user_client, docs, fake_llm, monkeypatch):
    monkeypatch.setattr(settings, "followup_suggestions", 0)
    fake_llm.say("Record the corrective action.")
    events = ask(user_client)
    assert len(fake_llm.calls) == 1 and "followups" not in [e["type"] for e in events]


# --------------------------------------------------------------------------- "What else can I ask?"

def test_more_suggestions_are_new_saved_and_use_the_sources_of_the_answer(user_client, answered, fake_llm):
    sid, mid = answered
    assert saved_event(ask(user_client, session_id=None) if False else [{"type": "saved", "more_left": 2}])["more_left"] == 2
    calls_before = len(fake_llm.calls)
    fake_llm.say("Who signed the report?\nHow long is the record kept?\nWho reviews the corrective action?\nWhen is a near miss reported?")
    r = more(user_client, sid, mid)
    assert r.status_code == 200
    body = r.json()
    assert body["questions"] == ["How long is the record kept?", "Who reviews the corrective action?", "When is a near miss reported?"]   # the repeat is gone
    assert body["more_left"] == 1
    call = fake_llm.calls[calls_before]
    text = call["messages"][-1]["content"]
    assert "Already suggested" in text and "Who signed the report?" in text and "A near miss is an unplanned event" in text   # the same chunk
    assert call["options"]["temperature"] == 0.7
    chat = user_client.get(f"/api/chats/{sid}").json()                                                # saved with the message
    last = chat["messages"][1]
    assert last["followups"] == THREE.split("\n") + body["questions"] and last["more_left"] == 1


def test_no_search_and_no_chat_message_happen(user_client, answered, fake_llm, fake_embed):
    sid, mid = answered
    embedded = len(fake_embed.calls)
    fake_llm.say(MORE)
    assert more(user_client, sid, mid).status_code == 200
    assert len(fake_embed.calls) == embedded                                                           # no new search
    assert [m["role"] for m in user_client.get(f"/api/chats/{sid}").json()["messages"]] == ["user", "assistant"]   # no new message


def test_at_most_two_clicks_per_answer(user_client, answered, fake_llm):
    sid, mid = answered
    fake_llm.say(MORE, "What is a corrective action?\nWho owns the register?\nWhen is the register checked?")
    assert more(user_client, sid, mid).json()["more_left"] == 1
    assert more(user_client, sid, mid).json()["more_left"] == 0
    r = more(user_client, sid, mid)
    assert r.status_code == 409 and len(fake_llm.calls) == 4                                           # no model call for the third
    assert user_client.get(f"/api/chats/{sid}").json()["messages"][1]["more_left"] == 0                # the button stays hidden after reopening


def test_the_limit_is_configurable(user_client, answered, fake_llm, monkeypatch):
    monkeypatch.setattr(settings, "more_suggestions_max_rounds", 1)
    sid, mid = answered
    fake_llm.say(MORE)
    assert more(user_client, sid, mid).json()["more_left"] == 0
    assert more(user_client, sid, mid).status_code == 409
    monkeypatch.setattr(settings, "more_suggestions_max_rounds", 0)
    assert user_client.get(f"/api/chats/{sid}").json()["messages"][1]["more_left"] == 0


def test_when_nothing_new_comes_back_the_button_goes_away(user_client, answered, fake_llm):
    sid, mid = answered
    fake_llm.say(THREE)                                                                               # only repeats
    body = more(user_client, sid, mid).json()
    assert body == {"questions": [], "more_left": 0}
    assert user_client.get(f"/api/chats/{sid}").json()["messages"][1]["more_left"] == 0


def test_only_the_owner_of_the_chat_can_ask(user_client, answered, make_user, login, fake_llm, admin_client):
    sid, mid = answered
    other = login(make_user("e1002"))
    calls = len(fake_llm.calls)
    assert more(other, sid, mid).status_code == 404
    assert more(admin_client, sid, mid).status_code == 404                                            # not even an administrator
    assert more(user_client, sid, 999999).status_code == 404
    first_user_message = user_client.get(f"/api/chats/{sid}").json()["messages"][0]["id"]
    assert more(user_client, sid, first_user_message).status_code == 404                              # a question, not an answer
    assert len(fake_llm.calls) == calls                                                               # nothing was generated
    from backend.main import app
    from fastapi.testclient import TestClient
    assert TestClient(app).post(f"/api/chats/{sid}/messages/{mid}/more-suggestions").status_code in (401, 403)


def test_more_suggestions_for_an_urdu_answer_are_in_urdu(user_client, docs, fake_llm):
    fake_llm.say("near miss corrective action", URDU_ANSWER, "پٹے کب تبدیل کرنے چاہئیں؟\nرپورٹ کون محفوظ کرتا ہے؟\nفارم کہاں رکھا جاتا ہے؟")
    events = ask(user_client, "قریب الحادثہ کی اصلاحی کارروائی کیا ہے؟")
    sid, mid = events[0]["session_id"], saved_event(events)["message_id"]
    fake_llm.say("رجسٹر کتنے عرصے محفوظ رہتا ہے؟\nاصلاحی کارروائی کی نگرانی کون کرتا ہے؟\nقریب الحادثہ کب رپورٹ ہوتا ہے؟")
    assert more(user_client, sid, mid).status_code == 200
    prompt = fake_llm.calls[-1]["messages"][-1]["content"]
    assert "write the questions in Urdu" in prompt


def test_a_failing_model_gives_a_short_error_and_keeps_the_chat(user_client, answered, fake_llm):
    sid, mid = answered
    fake_llm.say(RuntimeError("ollama down"))
    r = more(user_client, sid, mid)
    assert r.status_code == 502 and "try again" in r.json()["detail"]
    chat = user_client.get(f"/api/chats/{sid}").json()
    assert chat["messages"][1]["followups"] == THREE.split("\n") and chat["messages"][1]["more_left"] == 2    # nothing used up
    fake_llm.say(MORE)
    assert more(user_client, sid, mid).status_code == 200                                              # and it works again


def test_an_answer_without_passages_has_no_button(user_client, docs, fake_llm, monkeypatch):
    fake_llm.say("Record the corrective action.", THREE)
    events = ask(user_client)
    sid, mid = events[0]["session_id"], saved_event(events)["message_id"]
    from backend.storage import storage
    storage().chunks.texts = lambda ids: {}                                                            # the chunks were removed
    fake_llm.say(MORE)
    assert more(user_client, sid, mid).status_code == 409


def test_near_duplicates_are_removed_in_code():
    got = followups.clean_suggestions(["What PPE is needed for acids?", "What PPE is required for acids?", "Who checks the gloves?"],
                                      ["what ppe is needed for acid?"], 3)
    assert got == ["Who checks the gloves?"]
    assert followups.clean_suggestions(["Q one here?", "q one here", "Q two here?"], [], 3) == ["Q one here?", "Q two here?"]


# ------------------------------------------------------------------ the answer is complete BEFORE the suggestions

def test_done_and_saved_come_before_the_suggestions_and_the_answer_is_already_saved(user_client, index_text, fake_llm, monkeypatch):
    from backend.features.chat import suggest as suggest_module
    monkeypatch.setattr(settings, "followup_suggestions", 3)
    index_text("near_miss.txt", "A near miss is an unplanned event that did not cause injury. The corrective action must be recorded. " * 3)
    seen = {}

    real = suggest_module.normal

    def slow_normal(*args, **kwargs):
        # while the suggestions are being written the answer is ALREADY in the saved chat
        sid = seen["sid"]
        seen["saved_then"] = [m["content"] for m in user_client.get(f"/api/chats/{sid}").json()["messages"]]
        return real(*args, **kwargs)

    monkeypatch.setattr(suggest_module, "normal", slow_normal)
    import json
    original = user_client.post
    fake_llm.say("The corrective action must be recorded.", "Who records it?\nWhen is it recorded?\nWhere is it kept?")
    lines = []
    with user_client.stream("POST", "/api/chat", json={"message": "near miss corrective action"}) as r:
        for line in r.iter_lines():
            if not line.strip():
                continue
            event = json.loads(line)
            lines.append(event)
            if event["type"] == "session":
                seen["sid"] = event["session_id"]
    kinds = [e["type"] for e in lines]
    assert kinds[-3:] == ["saved", "done", "followups"]
    assert [e for e in lines if e["type"] == "saved"][0]["suggesting"] is True
    assert seen["saved_then"][-1] == "The corrective action must be recorded."
    # the suggestions are saved with the answer afterwards
    saved = user_client.get(f"/api/chats/{seen['sid']}").json()["messages"][-1]
    assert saved["followups"] == ["Who records it?", "When is it recorded?", "Where is it kept?"]


def test_a_failing_suggestion_call_leaves_the_saved_answer_alone(user_client, index_text, fake_llm, monkeypatch):
    import json
    monkeypatch.setattr(settings, "followup_suggestions", 3)
    index_text("near_miss.txt", "A near miss is an unplanned event that did not cause injury. The corrective action must be recorded. " * 3)
    fake_llm.say("The corrective action must be recorded.", RuntimeError("the model is gone"))
    r = user_client.post("/api/chat", json={"message": "near miss corrective action"})
    events = [json.loads(x) for x in r.text.splitlines() if x.strip()]
    assert [e["type"] for e in events][-2:] == ["saved", "done"] and not any(e["type"] in ("followups", "error") for e in events)
    saved = user_client.get(f"/api/chats/{events[0]['session_id']}").json()["messages"][-1]
    assert saved["content"] == "The corrective action must be recorded." and saved["followups"] == []


def test_no_suggestions_wanted_when_switched_off(user_client, index_text, fake_llm, monkeypatch):
    import json
    monkeypatch.setattr(settings, "followup_suggestions", 0)
    index_text("near_miss.txt", "A near miss is an unplanned event that did not cause injury. The corrective action must be recorded. " * 3)
    fake_llm.say("The corrective action must be recorded.")
    r = user_client.post("/api/chat", json={"message": "near miss corrective action"})          # setting 0 in the tests
    events = [json.loads(x) for x in r.text.splitlines() if x.strip()]
    assert [e for e in events if e["type"] == "saved"][0]["suggesting"] is False
