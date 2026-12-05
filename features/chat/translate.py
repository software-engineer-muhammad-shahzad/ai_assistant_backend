"""Urdu / mixed questions -> one English search query (for retrieval only).

The documents are in English. A question that is mainly non-English (Urdu or
Arabic script, or mixed Urdu + English) is turned into ONE short English query
by the chat model. The search then uses BOTH the original question and that
query. English questions are never changed and cost no extra model call.

If the translation fails for any reason, the original question is used alone.
"""
from __future__ import annotations

import logging
import re
import time
from dataclasses import dataclass

from backend.core import budget, llm
log = logging.getLogger("rag.translate")

# Arabic script (Urdu is written in it): the main block, supplements and presentation forms.
_ARABIC = re.compile("[؀-ۿݐ-ݿࢠ-ࣿﭐ-﷿ﹰ-﻿]")
MAX_QUERY_CHARS = 200
MAX_TOKENS = 60
THINKING_TOKENS = 1000     # extra tokens allowed for the thinking of a model that thinks

SYSTEM_PROMPT = (
    "You turn a question into ONE short English search query for a safety document search.\n"
    "Rules:\n"
    "- Translate the meaning into English.\n"
    "- Keep English technical terms, acronyms, chapter numbers and form codes exactly as they are "
    "(PPE, LOTO, LEL, H2S, SOP, chapter 4, Form F-12).\n"
    "- Words written in Urdu letters that are English words must be written in English "
    "(for example: چپٹر = chapter, ٹائٹل = title, پرمٹ = permit).\n"
    "- Output ONLY the query on one line. No explanation, no quotes, no notes, no Urdu."
)
# Examples for the small model (different from the questions used in the tests).
EXAMPLES = [
    ("hot work کے لیے permit کب ضروری ہے؟", "when is a permit required for hot work"),
    ("سیفٹی ہینڈ بک کا باب 2 کیا ہے؟", "safety handbook chapter 2"),
    ("H2S gas کا alarm level کیا ہے؟", "H2S gas alarm level"),
]


@dataclass
class Translation:
    original: str
    language: str                       # "english", "urdu", "mixed" or "non-English"
    english_query: str | None = None    # None: not translated (English question, or it failed)
    seconds: float = 0.0
    error: str | None = None


def detect_language(text: str) -> str:
    """"english" or a non-English label: "urdu" (Arabic script only), "mixed" (Arabic script + Latin
    letters) or "non-English" (another script)."""
    letters = [c for c in text if c.isalpha()]
    if not letters:
        return "english"
    arabic = sum(1 for c in letters if _ARABIC.match(c))
    latin = sum(1 for c in letters if c.isascii())
    other = len(letters) - arabic - latin
    if arabic >= 2:
        return "mixed" if latin >= 2 else "urdu"
    if (arabic + other) / len(letters) > 0.5:     # mostly non-ASCII letters (not Latin)
        return "non-English"
    return "english"


def _clean(raw: str) -> str | None:
    line = next((l.strip() for l in raw.strip().splitlines() if l.strip()), "")
    line = re.sub(r"^(english\s+)?(search\s+)?query\s*[:\-]\s*", "", line, flags=re.I)
    line = line.strip(" \t\"'`“”‘’*")
    if not line or _ARABIC.search(line):          # empty, or still Urdu: not a usable English query
        return None
    return line[:MAX_QUERY_CHARS]


def _restore_terms(query: str, original: str) -> str:
    """Acronyms and codes written in Latin letters in the question (PPE, H2S, F-12) keep their exact
    spelling, even if the small model changed their case."""
    for word in set(re.findall(r"[A-Za-z][A-Za-z0-9\-]*", original)):
        if any(c.isupper() for c in word[1:]) or any(c.isdigit() for c in word):
            query = re.sub(rf"(?<![A-Za-z0-9]){re.escape(word)}(?![A-Za-z0-9])", word, query, flags=re.I)
    return query


def prepare(question: str) -> Translation:
    """Detect the language and, for a non-English question, make the English query. Never raises."""
    question = question.strip()
    language = detect_language(question)
    result = Translation(original=question, language=language)
    if language == "english":
        return result
    started = time.perf_counter()
    try:
        messages = [{"role": "system", "content": SYSTEM_PROMPT}]
        for src, dst in EXAMPLES:
            messages += [{"role": "user", "content": src}, {"role": "assistant", "content": dst}]
        # A thinking model uses part of num_predict for its thinking, so it gets more room.
        options = {"temperature": 0, "num_predict": MAX_TOKENS + (THINKING_TOKENS if llm.thinks() else 0)}
        room = budget.prompt_limit(options["num_predict"]) - budget.estimate_messages(messages) - budget.PER_MESSAGE
        if budget.estimate_tokens(question) > room:           # an extremely long question: only its start is translated
            budget.warn("the question was shortened for the translation call")
            question = budget.clip_text(question, max(32, room))
        messages.append({"role": "user", "content": question})
        query = _clean(llm.chat_text(messages, options))
        if query is None:
            result.error = "the model did not return an English query"
        else:
            result.english_query = _restore_terms(query, question)
    except Exception as exc:
        result.error = f"{type(exc).__name__}: {exc}"
        log.error("translation failed, using the original question only: %s", result.error)
    result.seconds = round(time.perf_counter() - started, 2)
    return result
