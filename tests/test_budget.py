"""No silent truncation: a prompt that would not fit the context window is shortened by the application, with a warning."""
from __future__ import annotations

import pytest

from backend.core import budget
from backend.core.config import settings
from backend.features.chat import answer, condense, docqa, translate

PROSE = "The permit must be signed before the welding starts and kept at the work site. " * 40
SHEET = "| 12.5 | 0.003 | 48-B | 220V | Plant-C/7 | 15 min |\n" * 40


def chunk(i, text, rrf):
    return {"chunk_id": i, "doc_id": 1, "file_name": f"d{i}.txt", "page_number": i, "chunk_index": i, "chunk_text": text,
            "similarity": 0.5, "vector_similarity": 0.5, "rrf_score": rrf}


def fits(messages):
    return budget.estimate_messages(messages) <= budget.prompt_limit(budget.reserve_tokens())


# ------------------------------------------------------------------------------------------------- the estimate

def test_the_estimate_counts_spreadsheet_text_higher_than_prose():
    assert budget.estimate_tokens(SHEET) / len(SHEET) > 2 * budget.estimate_tokens(PROSE) / len(PROSE)
    assert 3.5 < len(PROSE) / budget.estimate_tokens(PROSE) < 6                   # prose: about 4.6 characters per token
    assert 1.2 < len(SHEET) / budget.estimate_tokens(SHEET) < 2.2                 # numbers and symbols: about 1.75


def test_urdu_text_has_its_own_rate():
    urdu = "ہاٹ ورک کے لیے پرمٹ ویلڈنگ سے پہلے ضروری ہے۔" * 10
    assert budget.estimate_tokens(urdu) > len(urdu.replace(" ", "")) * 0.5


def test_clip_text_gives_a_text_that_fits():
    clipped = budget.clip_text(PROSE, 100)
    assert 0 < len(clipped) < len(PROSE) and budget.estimate_tokens(clipped) <= 100
    assert budget.clip_text("short", 100) == "short"


def test_the_window_is_the_setting_and_the_reply_keeps_room(monkeypatch):
    monkeypatch.setattr(settings, "chat_num_ctx", 4096)
    assert budget.window() == 4096 and budget.prompt_limit(1024) == 3072
    monkeypatch.setattr(settings, "chat_model", "qwen3.5:9b")
    monkeypatch.setattr(settings, "chat_think", True)
    assert budget.reserve_tokens() == 2048                                          # never more than half of a small window
    monkeypatch.setattr(settings, "chat_num_ctx", 8192)
    assert budget.reserve_tokens() == 3072
    monkeypatch.setattr(settings, "chat_think", False)
    assert budget.reserve_tokens() == 1024


# ------------------------------------------------------------------------------------- the answer prompt

def test_a_prompt_that_fits_is_not_changed(capsys):
    chunks = [chunk(1, PROSE[:600], 0.03), chunk(2, PROSE[:600], 0.02)]
    history = [{"role": "user", "content": "hello"}, {"role": "assistant", "content": "hi"}]
    messages, used = answer.fit_messages("what is the rule?", chunks, history)
    assert used == chunks and len(messages) == 4 and "WARNING" not in capsys.readouterr().out


def test_the_oldest_history_goes_first(capsys):
    chunks = [chunk(1, PROSE[:900], 0.03), chunk(2, PROSE[:900], 0.02)]
    history = [{"role": "user" if i % 2 == 0 else "assistant", "content": f"message {i} " + "x" * 1400} for i in range(6)]
    messages, used = answer.fit_messages("what is the rule?", chunks, history)
    assert fits(messages) and used == chunks                                         # every chunk is kept
    kept = [m["content"] for m in messages[1:-1]]
    assert len(kept) < 6 and (not kept or kept[-1].startswith("message 5"))          # the newest history stays
    assert "oldest history message(s) left out" in capsys.readouterr().out


def test_then_the_lowest_ranked_chunks_go_and_the_best_stays(capsys):
    chunks = [chunk(i, SHEET[:1200], rrf) for i, rrf in ((1, 0.01), (2, 0.05), (3, 0.03), (4, 0.02), (5, 0.04))]
    messages, used = answer.fit_messages("what is the value?", chunks, [{"role": "user", "content": "earlier " * 30}])
    assert fits(messages) and 1 <= len(used) < 5
    assert [c["chunk_id"] for c in used] == sorted(c["chunk_id"] for c in used)    # reading order is kept
    best = max(chunks, key=lambda c: c["rrf_score"])
    assert best in used and chunks[0] not in used                                   # the lowest-ranked went first
    out = capsys.readouterr().out
    assert "WARNING" in out and "lowest-ranked chunk(s) left out" in out and "oldest history" in out


def test_nothing_larger_than_the_window_is_ever_built(capsys):
    huge = [chunk(1, SHEET * 30, 0.05)]
    messages, used = answer.fit_messages("question " * 800, huge, [])
    assert fits(messages) and len(used) == 1
    assert "shortened" in capsys.readouterr().out


@pytest.mark.parametrize("window", [2048, 4096, 8192])
def test_the_result_always_fits_whatever_the_window(monkeypatch, window):
    monkeypatch.setattr(settings, "chat_num_ctx", window)
    chunks = [chunk(i, SHEET[:1200], 0.01 * i) for i in range(1, 6)]
    history = [{"role": "user" if i % 2 == 0 else "assistant", "content": "y" * 1500} for i in range(6)]
    messages, _ = answer.fit_messages("q " * 200, chunks, history, english_query="english " * 20, non_english=True)
    assert fits(messages)


def test_the_sources_shown_are_the_chunks_really_sent(index_text, fake_llm, monkeypatch):
    monkeypatch.setattr(settings, "chat_num_ctx", 2048)
    for n in range(4):
        index_text(f"sheet{n}.txt", "Near miss corrective action record. " + SHEET[:1100])
    fake_llm.say("answer")
    events = list(answer.stream_answer("near miss corrective action record", []))
    sent = fake_llm.calls[0]["messages"][-1]["content"]
    shown = [e for e in events if e["type"] == "sources"][0]["sources"]
    assert shown and all(s["file_name"] in sent for s in shown)


# ------------------------------------------------------------------------------- follow-up rewrite, translation

def test_the_rewrite_drops_old_turns_that_do_not_fit(monkeypatch, fake_llm, capsys):
    from types import SimpleNamespace
    from backend.core import llm
    monkeypatch.setattr(llm, "_client", lambda timeout=None: SimpleNamespace(chat=fake_llm.chat))
    monkeypatch.setattr(settings, "chat_num_ctx", 1024)
    monkeypatch.setattr(settings, "condense_turns", 5)
    history = [{"role": "user" if i % 2 == 0 else "assistant", "content": f"turn {i} " + "z" * 480} for i in range(10)]
    fake_llm.say("A complete question?")
    query, _, error = condense.rewrite("and then?", history)
    assert query and error is None
    sent = fake_llm.calls[0]
    assert budget.estimate_messages(sent["messages"]) <= budget.prompt_limit(condense.MAX_TOKENS)
    assert sent["options"]["num_ctx"] == 1024 and "left out of the follow-up rewrite" in capsys.readouterr().out


def test_a_very_long_question_is_shortened_for_the_translation(fake_llm, capsys):
    fake_llm.say("english")
    translate.prepare("چپٹر 4 کے title کیا ہے؟ " * 400)
    assert budget.estimate_messages(fake_llm.calls[0]["messages"]) <= budget.prompt_limit(translate.MAX_TOKENS)
    assert "shortened for the translation call" in capsys.readouterr().out


# ------------------------------------------------------------------------------------------ whole documents

def test_a_dense_document_is_split_into_smaller_parts_than_prose():
    prose_chars = docqa.part_chars(PROSE * 20, docqa.FORMAT_RULES["summary"], "summarise")
    sheet_chars = docqa.part_chars(SHEET * 20, docqa.FORMAT_RULES["summary"], "summarise")
    assert 300 <= sheet_chars < prose_chars <= settings.doc_full_text_max_chars


def test_every_whole_document_call_fits_the_window(monkeypatch, fake_llm):
    pages = [(i, SHEET) for i in range(1, 13)]
    monkeypatch.setattr(docqa, "document_pages", lambda doc_id: pages)
    fake_llm.say(*(["note " * 60] * 40), "final answer")
    events = list(docqa.run("summary", 1, "plant.xlsx", "summarise it"))
    assert fake_llm.calls and all(fits(c["messages"]) for c in fake_llm.calls)
    assert len(fake_llm.calls) > 3 and any(e["type"] == "token" for e in events)
    assert all(c["options"]["num_ctx"] == settings.chat_num_ctx for c in fake_llm.calls)


def test_many_notes_are_combined_in_groups_before_the_final_answer(monkeypatch, fake_llm, capsys):
    notes = [f"note {i} " + "word " * 220 for i in range(12)]
    fake_llm.say(*(["group result " * 20] * 10), "final")
    joined = docqa._reduce(notes, "summary", "plant.xlsx", "summarise it")
    assert "WARNING" in capsys.readouterr().out
    assert fits(docqa._ask(docqa.REDUCE_RULES["summary"], f"Results for the parts of “plant.xlsx”:\n\n{joined}", "summarise it"))
