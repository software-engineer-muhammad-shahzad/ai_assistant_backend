"""The second search for a weak question (features/chat/second_chance.py) and the typo-tolerant word search (pg_trgm).
The reranker and the chat model are fakes."""
from __future__ import annotations

import pytest

from backend.core.config import settings
from backend.features.chat import answer, second_chance
from backend.features.search.search import search_by_mode
from backend.features.search.selection import Selection
from backend.storage import storage

WEAK_Q = "tell me the duty to ensur effective utiliaiton"
CLEAN_Q = "Who has the duty to ensure effective utilization?"


def weak(score=0.05):
    return Selection(reranked=True, best_rerank=score)


def strong(score=0.9):
    return Selection(reranked=True, best_rerank=score, chunks=[{"chunk_id": 1}])


class Search:
    def __init__(self, result=None, error=None):
        self.result, self.error, self.calls = result, error, []

    def __call__(self, question, owner_user=None, english_query=None, scope=None, relaxed=False):
        self.calls.append((question, owner_user, scope))
        if self.error:
            raise self.error
        return self.result


@pytest.fixture(autouse=True)
def on(monkeypatch):
    monkeypatch.setattr(settings, "second_chance_enabled", True)


@pytest.mark.parametrize("first", [strong(), strong(0.30), Selection(reranked=False), Selection(reranked=True)])
def test_no_second_chance_unless_the_reranker_score_is_below_the_minimum(fake_llm, first):
    search = Search(strong())
    assert second_chance.improve(first, WEAK_Q, search) is first
    assert not fake_llm.calls and not search.calls and first.second_chance is None


def test_switched_off_nothing_happens(fake_llm, monkeypatch):
    monkeypatch.setattr(settings, "second_chance_enabled", False)
    first = weak()
    assert second_chance.improve(first, WEAK_Q, Search(strong())) is first and not fake_llm.calls


def test_a_weak_search_is_rewritten_once_and_the_better_result_is_used(fake_llm):
    fake_llm.say(CLEAN_Q)
    search = Search(strong())
    result = second_chance.improve(weak(), WEAK_Q, search, "e1001", {"knowledge": "all", "uploads": None})
    assert result is search.result and search.calls == [(CLEAN_Q, "e1001", {"knowledge": "all", "uploads": None})]
    assert result.second_chance["query"] == CLEAN_Q and result.second_chance["used"] and result.second_chance["rescued"]
    assert len(fake_llm.calls) == 1


def test_one_retry_at_most_also_when_the_second_search_is_weak_too(fake_llm):
    fake_llm.say(CLEAN_Q)
    search = Search(weak(0.10))
    result = second_chance.improve(weak(0.05), WEAK_Q, search)
    assert len(fake_llm.calls) == 1 and len(search.calls) == 1
    assert result.second_chance["used"] and not result.second_chance["rescued"] and result.chunks == []


def test_a_worse_second_result_is_not_used(fake_llm):
    fake_llm.say(CLEAN_Q)
    first = weak(0.2)
    assert second_chance.improve(first, WEAK_Q, Search(weak(0.1))) is first
    assert first.second_chance["used"] is False


@pytest.mark.parametrize("reply", [RuntimeError("Ollama is down"), "", "سوال", WEAK_Q.upper()])
def test_a_failed_or_useless_rewrite_keeps_the_first_result(fake_llm, reply):
    fake_llm.say(reply)
    first, search = weak(), Search(strong())
    assert second_chance.improve(first, WEAK_Q, search) is first and not search.calls


def test_a_failing_second_search_keeps_the_first_result(fake_llm):
    fake_llm.say(CLEAN_Q)
    first = weak()
    assert second_chance.improve(first, WEAK_Q, Search(error=RuntimeError("database"))) is first


def test_a_rewrite_that_loses_a_number_is_not_used(fake_llm):
    fake_llm.say("What is the reporting time for a spill?")
    assert second_chance.rewrite("reportng time of level 2 spil") is None


def test_the_chat_saves_the_rewrite_as_the_search_question(fake_llm, monkeypatch):
    results = iter([weak(), Selection(reranked=True, best_rerank=0.2)])
    monkeypatch.setattr(answer, "select_chunks", lambda *a, **k: next(results))
    fake_llm.say(CLEAN_Q)
    events = list(answer.stream_answer(WEAK_Q))
    assert {"type": "search_used", "text": CLEAN_Q} in events


# ------------------------------------------------------------------ the typo-tolerant word search

def test_words_with_typos_find_the_passage(index_text):
    index_text("duty.txt", "It is now the duty of leadership to ensure effective utilization of held resources.")
    index_text("other.txt", "Welding screens protect other workers from sparks and light.")
    found = storage().chunks.trigram_search("utiliaiton of resorces", 10, None)
    assert [r["file_name"] for r in found] == ["duty.txt"] and found[0]["trigram_rank"] == 1
    assert storage().chunks.keyword_search("utiliaiton resorces", 10, None) == []


def test_the_typo_search_keeps_users_files_private_and_is_switchable(index_text, monkeypatch):
    index_text("mine.txt", "My private utilization checklist.", owner="e1001")
    trigram = lambda owner: storage().chunks.trigram_search("utiliaiton", 10, owner)
    assert trigram("e1002") == [] and trigram(None) == [] and len(trigram("e1001")) == 1
    hybrid = lambda: search_by_mode("utiliaiton", 10, "hybrid", "e1001")[0]["trigram_rank"]
    assert hybrid() == 1
    monkeypatch.setattr(settings, "trigram_enabled", False)
    assert hybrid() is None


def test_nothing_to_search_for_is_an_empty_list():
    assert storage().chunks.trigram_search("is it ok", 10, None) == []
