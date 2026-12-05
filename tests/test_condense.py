"""Follow-up questions are rewritten before the search (features/chat/condense.py). The model is replaced everywhere."""
from __future__ import annotations

import json
from types import SimpleNamespace

import pytest

from backend.core import llm, prompts
from backend.core.config import settings
from backend.features.chat import answer, condense, translate

HISTORY = [{"role": "user", "content": "What PPE is needed for handling acids?"},
           {"role": "assistant", "content": "Neoprene or nitrile gloves, chemical goggles with a face shield."}]
URDU_HISTORY = [{"role": "user", "content": "ہاٹ ورک کے لیے پرمٹ کب ضروری ہے؟"},
                {"role": "assistant", "content": "ویلڈنگ سے پہلے پرمٹ ضروری ہے۔"}]


@pytest.fixture
def on(monkeypatch, fake_llm):
    """The rewrite is switched on; the chat model is the fake. Records the timeout the short client was asked for."""
    monkeypatch.setattr(settings, "condense_enabled", True)
    monkeypatch.setattr(settings, "chat_model", "qwen3.5:9b")
    monkeypatch.setattr(settings, "qwen_think", True)           # thinking is ON for the answers; the rewrite must still switch it off
    fake_llm.timeouts = []

    def client(timeout=None):
        fake_llm.timeouts.append(timeout)
        return SimpleNamespace(chat=fake_llm.chat)

    monkeypatch.setattr(llm, "_client", client)
    return fake_llm


@pytest.fixture
def translation_calls(monkeypatch):
    """Counts the calls of the separate translation step (it must not run when the rewrite already wrote English)."""
    calls = []

    def fake_prepare(question):
        calls.append(question)
        language = translate.detect_language(question)
        return translate.Translation(original=question, language=language,
                                     english_query="translated by the translation step" if language != "english" else None)

    monkeypatch.setattr(translate, "prepare", fake_prepare)
    return calls


# ------------------------------------------------------------------------------------------------ the prompt file

def test_the_prompt_is_a_file_with_examples():
    text = prompts.load("condense.txt")
    assert text == condense.SYSTEM_PROMPT
    assert text.count("Output:") >= 4 and "Urdu" in text and "unchanged" in text      # examples: English, Urdu, a topic change
    assert any("؀" <= ch <= "ۿ" for ch in text)                                # a real Urdu example


def test_a_missing_or_empty_prompt_file_is_a_clear_error(tmp_path):
    with pytest.raises(RuntimeError, match="missing"):
        prompts.load("nothing.txt", folder=tmp_path)
    (tmp_path / "empty.txt").write_text("  \n", encoding="utf-8")
    with pytest.raises(RuntimeError, match="empty"):
        prompts.load("empty.txt", folder=tmp_path)


# ------------------------------------------------------------------------------------------------- no history

def test_without_history_there_is_no_rewrite_call(on, translation_calls):
    prepared = condense.prepare("What PPE is needed for solvents?", [])
    assert on.calls == [] and prepared.search_text == "What PPE is needed for solvents?"
    assert prepared.condensed is False and prepared.search_used is None and prepared.english_query is None
    assert translation_calls == ["What PPE is needed for solvents?"]                      # the normal path, as before


def test_an_urdu_question_without_history_is_translated_as_before(on, translation_calls):
    prepared = condense.prepare("سیفٹی ہینڈ بک کا باب 2 کیا ہے؟", None)
    assert on.calls == [] and translation_calls
    assert prepared.search_text == "سیفٹی ہینڈ بک کا باب 2 کیا ہے؟"                         # the original is searched
    assert prepared.english_query == "translated by the translation step"                 # plus the English query, as always


def test_the_switch_turns_the_rewrite_off(on, translation_calls, monkeypatch):
    monkeypatch.setattr(settings, "condense_enabled", False)
    prepared = condense.prepare("And for alkalis?", HISTORY)
    assert on.calls == [] and prepared.search_text == "And for alkalis?" and not prepared.condensed


# ------------------------------------------------------------------------------------------------ a follow-up

def test_a_follow_up_is_rewritten_and_the_rewrite_is_searched(on, translation_calls):
    on.say("What PPE is needed for alkalis?")
    prepared = condense.prepare("And for alkalis?", HISTORY)
    assert prepared.condensed and prepared.search_text == "What PPE is needed for alkalis?"
    assert prepared.search_used == "What PPE is needed for alkalis?"
    assert prepared.english_query is None                  # an English question has no separate English query
    assert prepared.translation.language == "english" and translation_calls == []
    assert len(on.calls) == 1


def test_the_call_is_short_deterministic_and_without_thinking(on):
    on.say("What PPE is needed for alkalis?")
    condense.prepare("And for alkalis?", HISTORY)
    call = on.calls[0]
    assert call["think"] is False                                       # the answers think (qwen_think is on here), this does not
    assert call["options"]["temperature"] == 0 and call["options"]["num_predict"] <= 100
    assert call["stream"] is False and on.timeouts == [settings.condense_timeout_seconds]
    assert call["options"]["num_ctx"] == answer.llm_options()["num_ctx"]    # the answer's context size: no model reload


def test_the_prompt_gets_the_last_turns_with_short_answers(on):
    long_answer = "Wear gloves. " * 100
    history = ([{"role": "user", "content": f"old question {i}"} if i % 2 == 0 else {"role": "assistant", "content": f"old answer {i}"}
                for i in range(10)]
               + [{"role": "user", "content": "A" * 400}, {"role": "assistant", "content": long_answer + "<followups>\nx?\n</followups>"}])
    on.say("A complete question?")
    condense.prepare("And for alkalis?", history)
    sent = on.calls[0]["messages"]
    assert sent[0]["role"] == "system" and sent[0]["content"] == condense.SYSTEM_PROMPT
    user = sent[1]["content"]
    assert "old question 0" not in user and "old answer 5" not in user                  # only the last 3 turns (6 messages)
    assert "A" * 400 in user                                                            # the question in full
    assert long_answer not in user and "followups" not in user                          # the answer is shortened, suggestions removed
    assert user.rstrip().endswith("New question: And for alkalis?\nOutput:")


def test_the_reply_is_cleaned_and_acronyms_keep_their_spelling(on):
    on.say('Output: "What is the h2s limit for confined space entry?"\nsome explanation')    # the model lower-cased the acronym
    prepared = condense.prepare("and the H2S limit?", HISTORY)
    assert prepared.search_text == "What is the H2S limit for confined space entry?"


def test_a_rewrite_that_changes_nothing_is_not_saved_as_a_search_query(on):
    on.say("What is the oxygen range for confined space entry?")
    prepared = condense.prepare("What is the oxygen range for confined space entry?", HISTORY)
    assert prepared.condensed and prepared.search_used is None


# ------------------------------------------------------------------------------------------- Urdu follow-ups

def test_an_urdu_follow_up_is_written_in_english_and_the_translation_is_skipped(on, translation_calls):
    on.say("What are the fire watch requirements for hot work?")
    prepared = condense.prepare("اور فائر واچ؟", URDU_HISTORY)
    assert translation_calls == [] and len(on.calls) == 1                               # ONE model call instead of two
    assert prepared.condensed and prepared.translation.language == "urdu"
    assert prepared.translation.english_query == "What are the fire watch requirements for hot work?"
    assert prepared.search_text == "What are the fire watch requirements for hot work?"
    assert prepared.english_query is None                                               # the rewrite is the only query searched
    assert prepared.search_used == prepared.search_text


# ---------------------------------------------------------------------------------------------------- failures

@pytest.mark.parametrize("reply", [RuntimeError("Ollama is down"), TimeoutError("read timed out"), "", "   \n", "اور الکلی کے لیے؟",
                                   "x" * 400])
def test_a_failed_rewrite_falls_back_to_the_question_as_typed(on, translation_calls, capsys, reply):
    on.say(reply)
    prepared = condense.prepare("And for alkalis?", HISTORY)
    assert prepared.search_text == "And for alkalis?" and not prepared.condensed
    assert prepared.condense_error and prepared.search_used is None
    assert "WARNING" in capsys.readouterr().out                                        # the failure is logged
    assert translation_calls == ["And for alkalis?"]                                    # then the normal path runs


def test_a_failed_urdu_rewrite_still_gets_the_normal_translation(on, translation_calls):
    on.say(TimeoutError("read timed out"))
    prepared = condense.prepare("اور فائر واچ؟", URDU_HISTORY)
    assert not prepared.condensed and prepared.search_text == "اور فائر واچ؟"
    assert prepared.english_query == "translated by the translation step"
    assert translation_calls == ["اور فائر واچ؟"]


# ------------------------------------------------------------------------ the whole chain, and what is saved

NEAR_MISS = "A near miss is an unplanned event that did not cause injury. The corrective action must be recorded. " * 3


def ask(client, message, session_id=None):
    body = {"message": message, **({"session_id": session_id} if session_id else {})}
    r = client.post("/api/chat", json=body)
    assert r.status_code == 200, r.text
    return [json.loads(line) for line in r.text.splitlines() if line.strip()]


def test_the_search_gets_the_rewrite_the_model_gets_the_original_and_the_rewrite_is_saved(user_client, index_text, on):
    index_text("near_miss.txt", NEAR_MISS)
    on.say("The corrective action must be recorded.")                                    # question 1: the answer
    first = ask(user_client, "near miss corrective action")
    sid = first[0]["session_id"]
    assert len(on.calls) == 1                                                            # no history: no rewrite call
    on.say("near miss corrective action", "It is recorded.")                             # question 2: the rewrite, then the answer
    events = ask(user_client, "and zzzz?", sid)
    assert [e for e in events if e["type"] == "sources"][0]["sources"][0]["file_name"] == "near_miss.txt"   # found only via the rewrite
    assert all(e["type"] != "search_used" for e in events)                               # an internal event: never sent to the browser
    assert all(e["type"] != "query" for e in events)                                     # and an English rewrite is not shown either
    rewrite_call, answer_call = on.calls[1], on.calls[2]
    assert rewrite_call["stream"] is False and answer_call["stream"] is True
    final_prompt = answer_call["messages"][-1]["content"]
    assert "Question: and zzzz?" in final_prompt and "near miss corrective action\n" not in final_prompt.split("Question:")[1]
    assert any(m["content"] == "near miss corrective action" for m in answer_call["messages"][:-1])    # the history is still sent
    saved = user_client.get(f"/api/chats/{sid}").json()["messages"]
    assert saved[2]["content"] == "and zzzz?" and saved[2]["search_query"] is None                 # the user's bubble is unchanged
    assert saved[3]["search_query"] == "near miss corrective action"                               # the answer keeps what was searched
    assert saved[1]["search_query"] is None                                                       # no rewrite, nothing saved


def test_a_failing_rewrite_never_blocks_the_answer(user_client, index_text, on):
    index_text("near_miss.txt", NEAR_MISS)
    on.say("First answer.")
    sid = ask(user_client, "near miss corrective action")[0]["session_id"]
    on.say(TimeoutError("read timed out"), "Still answered.")
    events = ask(user_client, "near miss corrective action again", sid)
    assert events[-1]["type"] == "done" and "".join(e.get("text", "") for e in events if e["type"] == "token") == "Still answered."
    saved = user_client.get(f"/api/chats/{sid}").json()["messages"]
    assert saved[3]["search_query"] is None


def test_an_urdu_follow_up_shows_the_english_meaning_as_before(user_client, index_text, on):
    index_text("near_miss.txt", NEAR_MISS)
    on.say("First answer.")
    sid = ask(user_client, "near miss corrective action")[0]["session_id"]
    on.say("near miss corrective action", "Answer.")
    events = ask(user_client, "اور اس کی اصلاحی کارروائی؟", sid)
    assert [e for e in events if e["type"] == "query"][0]["english"] == "near miss corrective action"
    saved = user_client.get(f"/api/chats/{sid}").json()["messages"]
    assert saved[2]["search_query"] == "near miss corrective action" and saved[3]["search_query"] == "near miss corrective action"
