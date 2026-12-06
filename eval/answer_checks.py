"""How an ANSWER is judged (no model involved): required facts, "not found" wording, citations, language.

Everything here works on plain text, so it is tested with fake answers (backend/tests/test_eval_answers.py).

Matching
    * text and variants are normalised the same way: lower case, Urdu / Arabic-Indic digits -> 0-9, the Arabic decimal and
      percent signs -> "." and "%", Arabic marks (diacritics, tatweel) removed, Arabic yeh / kaf -> the Urdu letters,
      "10 %" -> "10%", white space collapsed.
    * a variant that starts or ends with a digit must not be part of a longer number ("311" is not in "3115",
      "200 litres" is not in "1200 litres").
Answerable question:  answer_facts = [[variants of fact 1], [variants of fact 2], ...]
    correct = every fact found, partial = some, wrong = none.
Unanswerable question: forbidden = [text, ...] that must not appear as if it applied
    PASS          a "not found" wording and none of the forbidden texts
    PASS_CONTEXT  a "not found" wording AND a forbidden text (for example the other plants' officers given as context):
                  reported with the exact sentence(s) for a human to judge
    FAIL          no "not found" wording
"""
from __future__ import annotations

import re

from backend.features.chat import scopes

DIGITS = str.maketrans("٠١٢٣٤٥٦٧٨٩۰۱۲۳۴۵۶۷۸۹", "01234567890123456789")
_MARKS = re.compile("[ً-ٰٟـۖ-ۭ]")
_SPACE = re.compile(r"\s+")
_ARABIC = re.compile("[؀-ۿݐ-ݿࢠ-ࣿﭐ-﷿ﹰ-﻿]")
_MARKER = re.compile(r"\[\d+\]")

STANDARD_NOT_FOUND = tuple(scopes.NOT_FOUND_TEXTS) + tuple(scopes.NOT_FOUND_TEXTS_UR)   # the sentences the app itself writes (5 English, 5 Urdu)
STANDARD_ENGLISH = tuple(scopes.NOT_FOUND_TEXTS)

# Wordings of a "not found" answer, English and Urdu. A reply is "not found" when one of them appears.
NOT_FOUND_PHRASES = (
    "could not find", "couldn't find", "cannot find", "can't find", "unable to find", "did not find", "didn't find",
    "not found", "not mentioned", "is not mentioned", "are not mentioned", "does not mention", "do not mention", "doesn't mention",
    "no mention", "not covered", "does not cover", "do not cover", "not specified", "not provided", "not included", "not available in",
    "does not contain", "do not contain", "does not include", "do not include", "does not specify", "do not specify",
    "does not provide", "do not provide", "no information", "no relevant information", "not in the documents",
    "not in the approved documents", "not contain any information", "no details", "not addressed", "does not address",
    "do not address", "does not state", "do not state", "no record of", "there is no", "there are no",
    "نہیں ملا", "نہیں ملی", "نہیں ملے", "نہیں ملتا", "ذکر نہیں", "موجود نہیں", "معلومات نہیں", "دستیاب نہیں", "درج نہیں",
    "شامل نہیں", "نہیں بتایا", "نہیں کیا گیا", "کوئی معلومات", "نہیں پایا", "بیان نہیں",
)


def norm(text: str) -> str:
    text = (text or "").translate(DIGITS).replace("٫", ".").replace("٬", ",").replace("٪", "%")
    text = text.replace("ي", "ی").replace("ى", "ی").replace("ك", "ک").replace(" ", " ")
    text = _MARKS.sub("", text).casefold()
    text = re.sub(r"\s+%", "%", text)
    return _SPACE.sub(" ", text).strip()


def contains(text: str, variant: str) -> bool:
    """Is `variant` in `text` (both normalised)? A variant edged by a digit is not accepted inside a longer number."""
    t, v = norm(text), norm(variant)
    if not v:
        return False
    start = 0
    while True:
        i = t.find(v, start)
        if i < 0:
            return False
        before = t[i - 1] if i else ""
        after = t[i + len(v)] if i + len(v) < len(t) else ""
        digit_before = v[0].isdigit() and (before.isdigit() or (before == "." and i >= 2 and t[i - 2].isdigit()))
        digit_after = v[-1].isdigit() and (after.isdigit() or (after == "." and i + len(v) + 1 < len(t) and t[i + len(v) + 1].isdigit()))
        if not (digit_before or digit_after):
            return True
        start = i + 1


def check_facts(answer: str, facts: list[list[str]]) -> dict:
    """{"verdict": correct | partial | wrong, "found": [fact numbers], "missing": [fact numbers], "matched": {number: variant}}"""
    found, matched = [], {}
    for number, variants in enumerate(facts, start=1):
        hit = next((v for v in variants if contains(answer, v)), None)
        if hit is not None:
            found.append(number)
            matched[number] = hit
    missing = [n for n in range(1, len(facts) + 1) if n not in found]
    verdict = "correct" if not missing else "partial" if found else "wrong"
    return {"verdict": verdict, "found": found, "missing": missing, "matched": matched}


_DASHES = str.maketrans({"–": "-", "—": "-", "−": "-", "‑": "-"})


def _flat(text: str) -> str:
    """Dashes of every kind become "-" and the spaces around them go ("10 - 15", "10–15" and "10-15" are one thing)."""
    return re.sub(r"\s*-\s*", "-", (text or "").translate(_DASHES))


def check_forbidden(answer: str, phrases: list[str]) -> list[str]:
    """The `must_not_contain` phrases that appear in the answer (same normalisation as the facts: Urdu digits -> 0-9,
    case, Arabic marks, dashes; a number is never found inside a longer number)."""
    return [p for p in phrases if contains(_flat(answer), _flat(p))]


def sentences(text: str) -> list[str]:
    parts = re.split(r"(?<=[.!?۔؟])\s+|\n+", text or "")
    return [p.strip() for p in parts if p.strip()]


def is_standard_not_found(answer: str) -> bool:
    return norm(answer).rstrip(".") in {norm(s).rstrip(".") for s in STANDARD_NOT_FOUND}


def not_found_wording(answer: str) -> str | None:
    """The first "not found" wording in the answer (the standard sentence, or one of NOT_FOUND_PHRASES), else None."""
    if is_standard_not_found(answer):
        return "standard: " + answer.strip()
    text = norm(answer)
    return next((p for p in NOT_FOUND_PHRASES if norm(p) in text), None)


def check_unanswerable(answer: str, forbidden: list[str]) -> dict:
    wording = not_found_wording(answer)
    mentioned = [f for f in forbidden if contains(answer, f)]
    if wording is None:
        level = "FAIL"
    else:
        level = "PASS_CONTEXT" if mentioned else "PASS"
    context = [s for s in sentences(answer) if any(contains(s, f) for f in mentioned)]
    return {"level": level, "wording": wording, "standard": is_standard_not_found(answer), "forbidden_found": mentioned,
            "context_sentences": context}


def check_citations(sources: list[dict], expected_docs: list[str], answer: str) -> dict:
    """cited_ok = at least one source is shown and at least one of them is an expected document.
    markers = how many [n] markers the answer text itself has (reported, not scored)."""
    shown = [s.get("file_name") for s in sources if s.get("file_name")]
    return {"sources_shown": len(shown), "cited_ok": bool(shown) and any(d in shown for d in expected_docs),
            "expected_in_sources": sorted({d for d in expected_docs if d in shown}), "markers": len(_MARKER.findall(answer or ""))}


def arabic_share(text: str) -> float:
    """Share of the letters that are Arabic script (Urdu)."""
    letters = [c for c in text or "" if c.isalpha()]
    return sum(1 for c in letters if _ARABIC.match(c)) / len(letters) if letters else 0.0


URDU_MIN = 0.5      # an Urdu question: at least half of the letters in Urdu script (technical terms stay English)
ENGLISH_MAX = 0.1   # an English question: almost no Arabic script


def check_language(question_lang: str, answer: str, answer_language: str = "same_as_question") -> dict:
    """The language of the answer against the language of the question.

    answer_language is the app's ANSWER_LANGUAGE: "same_as_question" (the default; dev-v5) expects an Urdu answer to an Urdu
    or mixed question and an English answer to an English one; "english" expects an English answer to EVERY question.
    ok is None only for the app's standard ENGLISH not-found sentence where English is expected anyway."""
    share = round(arabic_share(answer), 3)
    english_expected = answer_language != "same_as_question" or question_lang == "en"
    if english_expected and norm(answer).rstrip(".") in {norm(s).rstrip(".") for s in STANDARD_ENGLISH}:
        return {"ok": None, "share": share, "note": "standard not-found sentence (English)"}
    if answer_language != "same_as_question":
        names = {"ur": "Urdu", "en": "English"}.get(question_lang, "mixed")
        return {"ok": share <= ENGLISH_MAX, "share": share, "note": f"{names} question: English answer expected (ANSWER_LANGUAGE=english)"}
    if question_lang in ("ur", "mixed"):
        label = "Urdu" if question_lang == "ur" else "mixed (Urdu script with English terms)"
        return {"ok": share >= URDU_MIN, "share": share, "note": f"{label} question: mainly Urdu script expected"}
    return {"ok": share <= ENGLISH_MAX, "share": share, "note": "English question: English expected"}


def check_answer(q: dict, answer: str, sources: list[dict], answer_language: str = "same_as_question") -> dict:
    """All checks of one answer (q = the question row of the set)."""
    out = {"language": check_language(q["lang"], answer, answer_language)}
    if q["answerable"]:
        facts = check_facts(answer, q.get("answer_facts") or [])
        wording = not_found_wording(answer)
        hits = check_forbidden(answer, q.get("must_not_contain") or [])
        if hits:
            facts["verdict"] = "wrong"                                   # a forbidden (dangerous) value is WRONG, whatever else is right
        facts["forbidden_hits"] = hits
        out["facts"] = facts
        out["false_refusal"] = bool(wording) and not facts["found"]
        out["citations"] = check_citations(sources, [e["doc"] for e in q["expected"]], answer)
        out["failures"] = ([] if facts["verdict"] == "correct" else
                           [f"{facts['verdict']}: missing fact(s) {facts['missing']}"])             + ([f"WRONG: contains the forbidden value(s) {hits}"] if hits else []) \
            + (["false refusal (answered as not found)"] if out["false_refusal"] else []) \
            + ([] if out["citations"]["cited_ok"] else ["no expected document among the sources shown"]) \
            + ([] if out["language"]["ok"] in (True, None) else ["wrong language"])
    else:
        un = check_unanswerable(answer, q.get("forbidden") or [])
        out["unanswerable"] = un
        out["failures"] = ([] if un["level"] == "PASS" else
                           [f"PASS_CONTEXT: mentions {un['forbidden_found']}"] if un["level"] == "PASS_CONTEXT" else
                           ["FAIL: no not-found wording (the answer states something)"]) \
            + ([] if out["language"]["ok"] in (True, None) else ["wrong language"])
    return out
