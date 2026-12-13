"""The language of the answer follows the language of the CURRENT question (ANSWER_LANGUAGE=same_as_question).

An Urdu question or a mixed one (Urdu script with English terms) gets an Urdu answer, an English question an English answer,
whatever the earlier messages of the chat were. After the answer is finished it is checked (mainly Urdu script or mainly Latin
letters); a mismatch is regenerated once (features/chat/answer.py)."""
from __future__ import annotations

import re

from backend.core.config import settings

URDU, ENGLISH, OTHER = "urdu", "english", "other"

URDU_MIN = 0.5        # an Urdu answer: at least half of the letters in Urdu script (technical terms stay English)
URDU_WORDS_MIN = 0.4  # ... or at least this share of its WORDS (English terms are much longer than Urdu words)
ENGLISH_MAX = 0.1     # an English answer: almost no Urdu script
MIN_LETTERS = 12      # a shorter answer (a code, a name, one number) is not judged

_ARABIC_RANGES = ((0x0600, 0x06FF), (0x0750, 0x077F), (0x08A0, 0x08FF), (0xFB50, 0xFDFF), (0xFE70, 0xFEFF))


def _is_arabic_script(ch: str) -> bool:
    code = ord(ch)
    return any(lo <= code <= hi for lo, hi in _ARABIC_RANGES)


def arabic_share(text: str) -> float:
    """Share of the letters that are Urdu / Arabic script."""
    letters = [c for c in text or "" if c.isalpha()]
    return sum(1 for c in letters if _is_arabic_script(c)) / len(letters) if letters else 0.0


def question_language(detected: str) -> str:
    """URDU for an Urdu or mixed question, ENGLISH for an English one, OTHER for another script.
    `detected` is translate.detect_language(question) (its label for the CURRENT question)."""
    if detected in ("urdu", "mixed"):
        return URDU
    return ENGLISH if detected == "english" else OTHER


def wanted(detected: str) -> str:
    """The language the answer must be in: ANSWER_LANGUAGE=english always English, otherwise the question's language."""
    if settings.answer_language != "same_as_question":
        return ENGLISH
    return question_language(detected)


# what may stay in Latin letters inside an Urdu sentence without making it English
_MAY_STAY = (
    re.compile(r"“[^”]*”\s*\([^()\n]*\)"),                  # a quoted source sentence with its file and page
    re.compile(r"\([^()\u0600-\u06FF]*\)"),                    # an English gloss in brackets: (Next calibration due)
    re.compile(r"\S+\.(?:pdf|docx?|pptx?|xlsx?|txt)\b", re.I),  # document names
    re.compile(r"\b(?=[\w/-]*\d)[\w/-]+"),                      # codes: GD4-77213, PBR-138
    re.compile(r"\b[A-Z]{2,}(?:-[A-Z]+)*\b"),                   # abbreviations: PPE, LEL, SIMS
)


def urdu_word_share(text: str) -> float:
    """Share of the words written in Urdu script, not counting codes, abbreviations, document names and bracketed glosses."""
    for pattern in _MAY_STAY:
        text = pattern.sub(" ", text or "")
    words = [w for w in re.split(r"[^\w\u064B-\u065F\u0670]+", text) if any(c.isalpha() for c in w)]
    return sum(1 for w in words if any(_is_arabic_script(c) for c in w)) / len(words) if words else 0.0


def is_urdu(answer: str) -> bool:
    """Mainly Urdu: by letters, or (an Urdu sentence full of English terms and codes) by words."""
    return arabic_share(answer) >= URDU_MIN or urdu_word_share(answer) >= URDU_WORDS_MIN


def mismatch(expected: str, answer: str) -> bool:
    """True when a finished answer is clearly in the other language (Urdu expected but mainly Latin letters, or the opposite)."""
    if expected not in (URDU, ENGLISH):
        return False
    if sum(1 for c in answer or "" if c.isalpha()) < MIN_LETTERS:
        return False
    return not is_urdu(answer) if expected == URDU else arabic_share(answer) > ENGLISH_MAX
