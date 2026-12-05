"""Follow-up questions: rewrite the new question into a complete one BEFORE the search.

"And for solvent transfer?" says nothing on its own, so a search for those words finds the wrong passages. When the chat
already has earlier messages, the chat model reads the last few turns and writes ONE standalone question. That question is
used ONLY for the search. The model that writes the answer still sees the user's own words and the chat history.

* No history -> nothing happens here: the question goes the same way as before (an Urdu / mixed question gets the normal
  translation call, an English question gets no model call at all).
* History, English question -> the rewritten English question is searched.
* History, Urdu / mixed question -> the same single call writes the standalone question directly in ENGLISH, so the separate
  translation call is not needed for that question.
* The call is short: thinking off, temperature 0, a small output limit and CONDENSE_TIMEOUT_SECONDS. Whatever goes wrong
  (error, timeout, empty or odd output) the question is searched as typed (through the normal path) and a warning is logged.
  A failure here must never block an answer.

The prompt is in backend/prompts/condense.txt (loaded when the server starts).
"""
from __future__ import annotations

import logging
import re
import time
from dataclasses import dataclass

from backend.core import budget, llm, prompts
from backend.core.config import settings
from backend.features.chat import followups, translate

log = logging.getLogger("rag.condense")

SYSTEM_PROMPT = prompts.load("condense.txt")      # a missing file stops the server at start-up, with a clear message

QUESTION_CHARS = 500          # a user's earlier question, in full up to this
ANSWER_CHARS = 200            # an earlier answer, shortened to this (the question matters, not the whole answer)
MAX_QUERY_CHARS = 300
MAX_TOKENS = 80


@dataclass
class Prepared:
    """What the search gets, and what is known about the language of the question."""
    translation: translate.Translation       # language, and the English query for an Urdu / mixed question
    search_text: str                         # the text that is searched (the typed question, or its rewritten form)
    condensed: bool = False                  # True: search_text is the rewritten question
    condense_seconds: float = 0.0
    condense_error: str | None = None        # why the rewrite was not used (None: not tried, or it worked)

    @property
    def english_query(self) -> str | None:
        """The extra English query for select_chunks. A rewritten question already is the English query."""
        return None if self.condensed else self.translation.english_query

    @property
    def search_used(self) -> str | None:
        """The rewritten question, when the rewrite changed it (saved with the answer; the plain translation of an Urdu question
        is saved the way it always was, with the question)."""
        if not self.condensed:
            return None
        same = " ".join(self.search_text.split()).casefold() == " ".join(self.translation.original.split()).casefold()
        return None if same else self.search_text


def recent_turns(history: list[dict]) -> list[dict]:
    """The last CONDENSE_TURNS question+answer pairs: questions in full, answers shortened. Suggested follow-up questions
    inside an old answer are removed first."""
    turns = []
    for item in history[-(settings.condense_turns * 2):]:
        role = item.get("role")
        content = str(item.get("content", "")).strip()
        if role not in ("user", "assistant") or not content:
            continue
        if role == "assistant":
            content = followups.clean_message(content)
        limit = ANSWER_CHARS if role == "assistant" else QUESTION_CHARS
        content = " ".join(content.split())
        if len(content) > limit:
            content = content[:limit].rstrip() + "…"
        if content:
            turns.append({"role": role, "content": content})
    return turns


def build_messages(question: str, turns: list[dict]) -> list[dict]:
    lines = [("User: " if t["role"] == "user" else "Assistant: ") + t["content"] for t in turns]
    user = "Conversation:\n" + "\n".join(lines) + f"\nNew question: {question}\nOutput:"
    return [{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": user}]


def _clean(raw: str, question: str) -> str | None:
    """The rewritten question from the model's reply, or None when the reply is not usable."""
    line = next((l.strip() for l in (raw or "").strip().splitlines() if l.strip()), "")
    line = re.sub(r"^(output|question|query|rewritten question|standalone question)\s*[:\-]\s*", "", line, flags=re.I)
    line = line.strip(" \t\"'`“”‘’*")
    if not line or translate._ARABIC.search(line) or len(line) > MAX_QUERY_CHARS:
        return None                                  # empty, still Urdu (the output must be English) or far too long
    return translate._restore_terms(line, question)


def rewrite(question: str, history: list[dict]) -> tuple[str | None, float, str | None]:
    """(the rewritten question or None, seconds, the reason when it is None). Never raises."""
    turns = recent_turns(history)
    limit = budget.prompt_limit(MAX_TOKENS)
    while turns and budget.estimate_messages(build_messages(question, turns)) > limit:
        turns.pop(0)                                  # too big for the window: the oldest turns go first
        budget.warn("the oldest turn was left out of the follow-up rewrite")
    if not turns:
        return None, 0.0, None
    started = time.perf_counter()
    try:
        raw = llm.chat_text(build_messages(question, turns),
                            {"temperature": 0, "num_predict": MAX_TOKENS},
                            timeout=settings.condense_timeout_seconds, no_think=True)
        query = _clean(raw, question)
        error = None if query else "the model did not return a usable question"
    except Exception as exc:                          # timeout, Ollama down, a bad reply: never block the answer
        query, error = None, f"{type(exc).__name__}: {exc}"
    seconds = round(time.perf_counter() - started, 2)
    if error:
        log.warning("follow-up rewrite not used, searching the question as typed (%s s): %s", seconds, error)
        print(f"[chat] WARNING: follow-up rewrite failed after {seconds:.1f} s ({error}); "
              "the question is searched as typed", flush=True)
    return query, seconds, error


def prepare(question: str, history: list[dict] | None) -> Prepared:
    """Everything the search needs from the question: the text to search and its language.

    Without history this is exactly translate.prepare (no extra model call)."""
    question = question.strip()
    if settings.condense_enabled and history:
        query, seconds, error = rewrite(question, history)
        if query:
            language = translate.detect_language(question)
            translation = translate.Translation(original=question, language=language, seconds=seconds,
                                                english_query=query if language != "english" else None)
            return Prepared(translation, query, condensed=True, condense_seconds=seconds)
        tr = translate.prepare(question)             # the normal path (an Urdu question is translated as before)
        return Prepared(tr, question, condense_seconds=seconds, condense_error=error)
    tr = translate.prepare(question)
    return Prepared(tr, question)
