"""Words in a question. They never choose where the chatbot searches (the user's "Search in" selection does that);
they are only used to

  * recognise a whole-document request (summarize, key points, extract key facts, exact quotes), and
  * SUGGEST a different selection ("Search only <file>?") that the user can accept with one click.

The word lists are in scope_words.json (next to this file) so they can be extended without changing code.
"""
from __future__ import annotations

import json
import re
from pathlib import Path

from backend.core.config import settings

SUMMARY, KEY_POINTS, KEY_FACTS, QUOTES = "summary", "key_points", "key_facts", "quotes"
TASKS = (SUMMARY, KEY_POINTS, KEY_FACTS, QUOTES)

WORDS_FILE = Path(__file__).with_name("scope_words.json")

THIS_DOC, MY_UPLOADS, KNOWLEDGE = "THIS_DOC", "MY_UPLOADS", "KNOWLEDGE"      # what the words talk about

# the "not in the documents" sentences come from the department profile (profile.toml, [texts])
NOT_FOUND_SINGLE = settings.profile.texts["not_found_single"]
NOT_FOUND_SELECTED = settings.profile.texts["not_found_selected"]
NOT_FOUND_KNOWLEDGE = settings.profile.texts["not_found_knowledge"]
NOT_FOUND_MINE = settings.profile.texts["not_found_mine"]
NOT_FOUND_ALL = settings.profile.texts["not_found_all"]
NOT_FOUND_TEXTS = (NOT_FOUND_SINGLE, NOT_FOUND_SELECTED, NOT_FOUND_KNOWLEDGE, NOT_FOUND_MINE, NOT_FOUND_ALL)


def _load() -> dict:
    data = json.loads(WORDS_FILE.read_text(encoding="utf-8"))
    return {k: v for k, v in data.items() if not k.startswith("_")}


WORDS = _load()


def _is_urdu(phrase: str) -> bool:
    return any("؀" <= ch <= "ۿ" for ch in phrase)


def _has(text: str, phrases: list[str]) -> bool:
    """English phrases must match whole words; Urdu phrases match anywhere (Urdu is not split by spaces the same way)."""
    for phrase in phrases:
        phrase = phrase.lower()
        if _is_urdu(phrase):
            if phrase in text:
                return True
        elif re.search(rf"(?<!\w){re.escape(phrase)}(?!\w)", text):
            return True
    return False


def normalize(question: str) -> str:
    return " ".join(question.lower().replace("’", "'").split())


def detect_task(question: str) -> str | None:
    """The kind of whole-document output the words ask for (None = a normal question)."""
    text = normalize(question)
    if not _has(text, WORDS["whole_document"]):
        return None
    for task in (QUOTES, KEY_FACTS, KEY_POINTS, SUMMARY):
        if _has(text, WORDS["formats"][task]):
            return task
    return None


def words_about(question: str, has_document: bool) -> str | None:
    """What the user's words refer to: THIS_DOC (this document / the attached file), MY_UPLOADS, KNOWLEDGE or None.
    The most specific wins. The word "it" only counts when a document is attached and nothing else matched."""
    text = normalize(question)
    for name, key in ((THIS_DOC, "this_doc"), (MY_UPLOADS, "my_uploads"), (KNOWLEDGE, "knowledge")):
        if _has(text, WORDS[key]):
            return name
    if has_document and _has(text, WORDS["this_doc_weak"]):
        return THIS_DOC
    return None


def is_not_found(answer: str) -> bool:
    """True for the standard 'not in the documents' answers (so the chat records answer_found = false)."""
    text = answer.strip()
    return text in NOT_FOUND_TEXTS or bool(re.search(r"\bdo(?:es)? not mention\b", text[:200], re.I))
