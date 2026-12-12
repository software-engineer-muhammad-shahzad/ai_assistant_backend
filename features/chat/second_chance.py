"""A second search for a weak one: the question is rewritten once into a clean search question.

Officers ask in their own words, with typos ("tell me the duty to ensur ..."). When the reranker's best score of the
first search is below RERANK_MIN_SCORE (the answer would be "not found"), the chat model rewrites the question ONCE
(spelling fixed, filler removed; Urdu -> English), the search runs again and the better of the two results is used. Only
weak searches pay the extra call. Whatever goes wrong, the first result stays. The prompt is in
backend/prompts/second_chance.txt.
"""
from __future__ import annotations

import logging
import re
import time

from backend.core import llm, prompts
from backend.core.config import settings
from backend.features.chat import condense
from backend.features.search.selection import Selection

log = logging.getLogger("rag.second_chance")

SYSTEM_PROMPT = prompts.load("second_chance.txt")      # a missing file stops the server at start-up


def is_weak(selection: Selection) -> bool:
    return (selection.reranked and selection.best_rerank is not None
            and selection.best_rerank < settings.rerank_min_score)


def rewrite(question: str) -> str | None:
    """The clean search question, or None when there is no usable rewrite. Never raises."""
    messages = [{"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": f"Input: {question[:condense.QUESTION_CHARS]}\nOutput:"}]
    try:
        raw = llm.chat_text(messages, {"temperature": 0, "num_predict": condense.MAX_TOKENS},
                            timeout=settings.condense_timeout_seconds, no_think=True)
        query = condense._clean(raw, question)
    except Exception as exc:                          # timeout, Ollama down, a bad reply: never block the answer
        log.warning("second-chance rewrite failed: %s: %s", type(exc).__name__, exc)
        return None
    if query and set(re.findall(r"[0-9]+", question)) - set(re.findall(r"[0-9]+", query)):
        log.warning("second-chance rewrite lost a number and is not used: %s", query)
        return None
    return query


def improve(selection: Selection, question: str, search, owner_user: str | None = None,
            scope: dict | None = None) -> Selection:
    """`selection`, or the result of ONE second search when the first one was weak. `search` is select_chunks.
    The returned selection says what happened in `.second_chance` (None: not tried)."""
    if not settings.second_chance_enabled or not is_weak(selection):
        return selection
    started = time.perf_counter()
    query = rewrite(question)
    info = {"query": query, "used": False, "rescued": False, "first_best": selection.best_rerank, "second_best": None}
    selection.second_chance = info
    if not query or " ".join(query.split()).casefold() == " ".join(question.split()).casefold():
        return selection
    try:
        second = search(query, owner_user, None, scope=scope)
    except Exception as exc:
        log.warning("second-chance search failed: %s", exc)
        return selection
    info["second_best"] = second.best_rerank
    better = second.best_rerank is not None and second.best_rerank > selection.best_rerank
    info["used"] = better
    info["rescued"] = better and not selection.chunks and bool(second.chunks)
    info["seconds"] = round(time.perf_counter() - started, 1)
    line = (f"[chat] second chance: {question[:120]!r} scored {selection.best_rerank:.3f}; searched again as {query!r}: "
            f"{second.best_rerank if second.best_rerank is not None else '-'} -> {'used' if better else 'not used'}")
    print(line.encode("ascii", "backslashreplace").decode(), flush=True)
    if better:
        second.second_chance = info
        return second
    return selection
