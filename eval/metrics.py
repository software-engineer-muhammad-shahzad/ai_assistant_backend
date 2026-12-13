"""The hit rule and the metrics of the retrieval evaluation. Pure functions: no database, no models, no settings.

A retrieved chunk is a HIT for an expected item when it comes from the expected document AND contains at least one of
the item's `must_contain` phrases (case-insensitive, whitespace-normalised). Where the chunk boundaries fall does not
matter, so the question set stays valid when the chunking changes.
"""
from __future__ import annotations

import re
import unicodedata

LANGS = ("en", "ur", "mixed")
RANK_CUTOFFS = (1, 3, 5)
CATEGORIES = ("fact", "multi_doc", "scanned", "followup", "unanswerable", "unanswerable_tricky")
UNANSWERABLE_CATEGORIES = ("unanswerable", "unanswerable_tricky")
NO_VERSION = "unversioned"          # a set (or a baseline) from before set versions existed


def normalize(text: str) -> str:
    """Lower case, one space between words (line breaks, tabs and non-breaking spaces count as spaces)."""
    return re.sub(r"\s+", " ", unicodedata.normalize("NFKC", text or "")).strip().casefold()


def matches_item(chunk: dict, item: dict) -> bool:
    """Is this chunk a hit for this expected item {doc, location, must_contain}?"""
    if normalize(chunk.get("file_name", "")) != normalize(item["doc"]):
        return False
    text = normalize(chunk.get("chunk_text", ""))
    return any(normalize(p) in text for p in item["must_contain"] if normalize(p))


def hit_items(chunk: dict, expected: list[dict]) -> list[int]:
    """Indexes of the expected items this chunk is a hit for."""
    return [i for i, item in enumerate(expected) if matches_item(chunk, item)]


def score_question(question: dict, ranked: list[dict], selected: list[dict]) -> dict:
    """The facts about one question.

    ranked    all candidates of the search, best first (the order the search put them in)
    selected  the chunks the selection rules would send to the chat model (maybe none)
    """
    expected = question.get("expected") or []
    answerable = bool(question["answerable"])
    hits = [bool(hit_items(c, expected)) for c in ranked]
    first = next((i + 1 for i, h in enumerate(hits) if h), None)
    found5 = {i for c in ranked[:5] for i in hit_items(c, expected)}
    found_sent = {i for c in selected for i in hit_items(c, expected)}
    return {
        "id": question["id"], "lang": question["lang"], "category": question.get("category"), "answerable": answerable,
        "hits": hits, "first_hit_rank": first if answerable else None,
        "recall5": (len(found5) / len(expected)) if (answerable and expected) else None,
        "selected_count": len(selected),
        "sent_hit": (bool(found_sent) if answerable else None),    # a hit is among the chunks sent to the model
        "not_found_ok": (len(selected) == 0) if not answerable else None,
        "false_not_found": (len(selected) == 0) if answerable else None,
    }


def _mean(values: list[float]) -> float | None:
    return sum(values) / len(values) if values else None


def summarize(scores: list[dict], search_ms: list[float]) -> dict:
    """Overall metrics of a list of scored questions (every number is None when it has nothing to average)."""
    ans = [s for s in scores if s["answerable"]]
    unans = [s for s in scores if not s["answerable"]]
    out: dict = {"questions": len(scores), "answerable": len(ans), "unanswerable": len(unans)}
    for k in RANK_CUTOFFS:
        out[f"hit@{k}"] = _mean([1.0 if (s["first_hit_rank"] and s["first_hit_rank"] <= k) else 0.0 for s in ans])
    out["recall@5"] = _mean([s["recall5"] for s in ans if s["recall5"] is not None])
    out["mrr"] = _mean([1.0 / s["first_hit_rank"] if s["first_hit_rank"] else 0.0 for s in ans])
    out["sent_hit"] = _mean([1.0 if s["sent_hit"] else 0.0 for s in ans])
    out["not_found_accuracy"] = _mean([1.0 if s["not_found_ok"] else 0.0 for s in unans])
    out["false_not_found"] = _mean([1.0 if s["false_not_found"] else 0.0 for s in ans])
    out["avg_search_ms"] = _mean(search_ms)
    out["max_search_ms"] = max(search_ms) if search_ms else None
    return out


def summarize_by_lang(scores: list[dict], search_ms: dict[str, float]) -> dict:
    """{"all": ..., "en": ..., "ur": ..., "mixed": ...}; a language without questions is left out."""
    result = {"all": summarize(scores, list(search_ms.values()))}
    for lang in LANGS:
        part = [s for s in scores if s["lang"] == lang]
        if part:
            result[lang] = summarize(part, [search_ms[s["id"]] for s in part])
    return result


def summarize_by_category(scores: list[dict], search_ms: dict[str, float]) -> dict:
    """{category: metrics} for the categories that have questions (in the fixed order of CATEGORIES)."""
    result = {}
    for category in CATEGORIES:
        part = [s for s in scores if s.get("category") == category]
        if part:
            result[category] = summarize(part, [search_ms[s["id"]] for s in part])
    return result


def split_set(rows: list[dict]) -> tuple[dict, list[dict]]:
    """A set file may start with one header line {"_meta": {"set_version": "dev-v2"}}.
    Returns (the header's content, the questions)."""
    meta = {}
    questions = []
    for row in rows:
        if "_meta" in row:
            meta.update(row["_meta"])
        else:
            questions.append(row)
    return meta, questions


def quick_only(rows: list[dict]) -> list[dict]:
    """The questions marked "quick": the routine check (--quick). The full set is for milestones."""
    return [q for q in rows if q.get("quick")]


def not_comparable_runs(old: dict, set_version: str, quick: bool, ids: list) -> str | None:
    """None when this run (set version, --quick or not, question ids) may be compared with the saved run `old`."""
    old_quick = bool(old["run"].get("quick"))
    if old_quick != quick:
        name = lambda q: "a QUICK run (--quick)" if q else "a FULL run"
        return (f"The baseline is {name(old_quick)} and this is {name(quick)}: they measure different questions. "
                "Compare quick with quick and full with full.")
    problem = not_comparable(old["run"].get("set_version"), set_version)
    if problem:
        return problem
    if quick and sorted(q["id"] for q in old["questions"]) != sorted(ids):
        return "The quick questions have changed since this baseline: save a new quick baseline."
    return None


def not_comparable(old_version: str | None, new_version: str | None) -> str | None:
    """None when two runs may be compared; otherwise the message to show. Baselines of different set
    versions measure different questions, so their numbers say nothing about each other."""
    old, new = old_version or NO_VERSION, new_version or NO_VERSION
    if old == new:
        return None
    return (f"These runs use different question sets: the baseline was run on set '{old}', this run uses set '{new}'. "
            "Their numbers cannot be compared. Run the old set again, or save a new baseline for this set.")


def question_verdict(score: dict) -> tuple:
    """A comparable quality of one question (bigger is better), for 'improved / worse / same'."""
    if score["answerable"]:
        rank = score["first_hit_rank"]
        return (score["recall5"] or 0.0, 1.0 / rank if rank else 0.0, 0.0 if score["false_not_found"] else 1.0)
    return (1.0 if score["not_found_ok"] else 0.0, 0.0, 0.0)


def compare_questions(old: dict, new: dict) -> str:
    a, b = question_verdict(old), question_verdict(new)
    return "improved" if b > a else "worse" if b < a else "same"


def validate_set(rows: list[dict]) -> list[str]:
    """Problems of an evaluation set (empty list = fine)."""
    problems: list[str] = []
    seen: set = set()
    for n, q in enumerate(rows, start=1):
        where = f"line {n} ({q.get('id', '?')})"
        for key in ("id", "question", "lang", "answerable", "expected"):
            if key not in q:
                problems.append(f"{where}: missing '{key}'")
        if q.get("id") in seen:
            problems.append(f"{where}: duplicate id")
        seen.add(q.get("id"))
        if q.get("lang") not in LANGS:
            problems.append(f"{where}: lang must be one of {', '.join(LANGS)}")
        if not isinstance(q.get("answerable"), bool):
            problems.append(f"{where}: answerable must be true or false")
        expected = q.get("expected") or []
        if q.get("answerable") is True and not expected:
            problems.append(f"{where}: an answerable question needs at least one expected item")
        if q.get("answerable") is False and expected:
            problems.append(f"{where}: an unanswerable question must have an empty expected list")
        if not isinstance(q.get("quick", False), bool):
            problems.append(f"{where}: quick must be true or false")
        category = q.get("category")
        if category is not None:
            if category not in CATEGORIES:
                problems.append(f"{where}: category must be one of {', '.join(CATEGORIES)}")
            elif (category in UNANSWERABLE_CATEGORIES) != (q.get("answerable") is False):
                problems.append(f"{where}: category '{category}' does not fit answerable={q.get('answerable')}")
            elif category == "followup" and not q.get("history"):
                problems.append(f"{where}: a followup question needs a 'history'")
        history = q.get("history")
        if history is not None:
            if not isinstance(history, list) or not history or not all(
                    isinstance(t, dict) and t.get("role") in ("user", "assistant") and str(t.get("content", "")).strip()
                    for t in history):
                problems.append(f"{where}: history must be a list of {{\"role\": \"user\"|\"assistant\", \"content\": \"...\"}}")
        facts = q.get("answer_facts")
        if facts is not None and (q.get("answerable") is not True or not isinstance(facts, list) or not facts or not all(
                isinstance(f, list) and f and all(isinstance(v, str) and v.strip() for v in f) for f in facts)):
            problems.append(f"{where}: answer_facts must be a list of facts, each a list of text variants (answerable questions only)")
        forbidden = q.get("forbidden")
        if forbidden is not None and (q.get("answerable") is not False or not isinstance(forbidden, list)
                                      or not all(isinstance(v, str) and v.strip() for v in forbidden)):
            problems.append(f"{where}: forbidden must be a list of texts (unanswerable questions only)")
        banned = q.get("must_not_contain")
        if banned is not None and (q.get("answerable") is not True or not isinstance(banned, list) or not banned
                                   or not all(isinstance(v, str) and v.strip() for v in banned)):
            problems.append(f"{where}: must_not_contain must be a list of texts (answerable questions only)")
        for item in expected:
            if not item.get("doc") or not item.get("must_contain") or len(item["must_contain"]) > 3:
                problems.append(f"{where}: every expected item needs 'doc' and 1-3 'must_contain' phrases")
    return problems
