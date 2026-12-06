"""The language of the answer follows the language of the CURRENT question (ANSWER_LANGUAGE=same_as_question).

An Urdu question or a mixed one (Urdu script with English terms) gets an Urdu answer, an English question an English answer,
whatever the earlier messages of the chat were. After the answer is finished it is checked (mainly Urdu script or mainly Latin
letters); a mismatch is regenerated once (features/chat/answer.py)."""
from __future__ import annotations

from backend.core.config import settings

URDU, ENGLISH, OTHER = "urdu", "english", "other"

URDU_MIN = 0.5        # an Urdu answer: at least half of the letters in Urdu script (technical terms stay English)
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


def mismatch(expected: str, answer: str) -> bool:
    """True when a finished answer is clearly in the other language (Urdu expected but mainly Latin letters, or the opposite)."""
    if expected not in (URDU, ENGLISH):
        return False
    if sum(1 for c in answer or "" if c.isalpha()) < MIN_LETTERS:
        return False
    share = arabic_share(answer)
    return share < URDU_MIN if expected == URDU else share > ENGLISH_MAX
