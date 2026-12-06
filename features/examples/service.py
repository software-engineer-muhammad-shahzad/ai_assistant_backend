"""Example questions for the welcome screen, written from the knowledge-base documents (and managed by an administrator).

When a knowledge document is READY, the chat model writes questions from passages spread over the WHOLE document (one batch of passages
per slice of the document, so different chapters are covered). How many: about one per EXAMPLES_PAGES_PER_QUESTION pages, between
EXAMPLES_MIN_PER_DOC and EXAMPLES_MAX_PER_DOC. A question that refers to its source ("the handbook", "this document") or is a near repeat
is rejected, and the rest is tried with the normal search (reranker included): it is kept only when the best reranker score is at least
EXAMPLE_MIN_SCORE (never below RERANK_MIN_SCORE) AND the best passage comes from that same document. A separate background thread does
this one document at a time, after indexing: an upload never waits for it.

An automatic rebuild keeps the manual and hidden questions and never writes a question again that was removed from the document.
"""
from __future__ import annotations

import math
import queue
import random
import re
import sys
import threading
from dataclasses import dataclass, field

from backend.core import budget, llm, prompts
from backend.core.config import settings
from backend.features.chat import followups
from backend.features.search import selection
from backend.storage import storage

PARTS = prompts.sections("example_questions.txt", ("system", "user"))
PASSAGES = 4                  # passages of one slice of the document that the model reads
PASSAGE_CHARS = 900
BATCH_QUESTIONS = 5           # questions asked for per model call (and per slice of the document)
EXTRA_CANDIDATES = 3          # asked for on top, because some do not survive the checks
ROUNDS = 2                    # a second round asks for replacements when the first one came up short
TIMEOUT_SECONDS = 240.0
WELCOME_COUNT = 4             # questions on a new chat's welcome screen
CHARS_PER_PAGE = 3000         # a Word / Excel file has no pages: its text length is turned into pages with this
PAGED_TYPES = ("pdf", "pptx")
MIN_WORDS, MAX_CHARS = 3, 300
NEAR_DUPLICATE = 0.5          # word overlap from which two questions of the pool count as repeats
SEARCH_SCOPE = {"knowledge": "all", "uploads": None}      # the same documents every user can search


def _log(line: str) -> None:
    encoding = sys.stdout.encoding or "utf-8"
    print(line.encode(encoding, "replace").decode(encoding), flush=True)


@dataclass
class Result:
    doc_id: int
    file_name: str = ""
    wanted: int = 0
    kept: list[dict] = field(default_factory=list)       # {question, score}
    dropped: list[dict] = field(default_factory=list)    # {question, reason, score, found_in}
    error: str | None = None


# ------------------------------------------------------------------------------------------- how many, from where

def size_in_pages(file_type: str | None, page_count: int | None, chars: int) -> float:
    """The size of a document in pages: the real page count of a PDF / slide deck, else its text length in "pages"."""
    if (file_type or "").lower() in PAGED_TYPES and page_count:
        return float(page_count)
    return max(1.0, chars / CHARS_PER_PAGE)


def target_count(file_type: str | None, page_count: int | None, chars: int) -> int:
    """About 1 question per EXAMPLES_PAGES_PER_QUESTION pages, at least EXAMPLES_MIN_PER_DOC, at most EXAMPLES_MAX_PER_DOC."""
    pages = size_in_pages(file_type, page_count, chars)
    wanted = round(pages / settings.examples_pages_per_question)
    return max(settings.examples_min_per_doc, min(settings.examples_max_per_doc, wanted))


def slices(items: list, parts: int) -> list[list]:
    """`items` cut into `parts` consecutive, nearly equal slices (empty ones are left out)."""
    parts = max(1, min(parts, len(items))) if items else 1
    size = len(items) / parts
    return [part for part in (items[round(i * size):round((i + 1) * size)] for i in range(parts)) if part]


def spread(items: list, count: int, shift: int = 0) -> list:
    """`count` items spread evenly over `items` (a different set when `shift` changes)."""
    if len(items) <= count:
        return list(items)
    step = len(items) / count
    return [items[min(len(items) - 1, int(i * step + step * ((shift % 3) + 1) / 4))] for i in range(count)]


# ------------------------------------------------------------------------------------------------ wording

# the noun must be written in lower case ("the handbook"); "the Manual of PN Safety" or "the HIRM Guidebook" are real names and are fine
_SOURCE_NOUN = r"(?:hand\s?book|manual|documents?|docs?|sops?|SOPs?|guidebook|guidelines?|guide|text|passage|paragraph|pdf|presentation|file|chapter|section|page|slides?)"
_THIS_NOUN = (r"(?:hand\s?book|manual|documents?|sop|policy|guide(?:book|line|lines)?|text|passage|paragraph|pdf|presentation|file|chapter|section|page|slides?|"
              r"procedure|plan|report|training|table|annex|appendix|form|checklist|standard|regulation)")
_BAD_WORDING = [
    (re.compile(rf"\b(?i:the)\s+{_SOURCE_NOUN}\b"), "refers to its source"),
    (re.compile(rf"\b(?:this|these|those|above|following)\s+{_THIS_NOUN}\b", re.I), "refers to its source"),
    (re.compile(r"\b(?:do|does|did|is|are|was|were|can|must|should|will|would)\s+(?:it|they|this|that|these|those)\b", re.I), "a pronoun without its noun"),
    (re.compile(r"\b(?:according to|as per|as stated|as mentioned|mentioned (?:above|below|earlier)|described (?:above|below)|in (?:the|this) (?:text|passage))\b", re.I),
     "refers to its source"),
    (re.compile(r"^\s*(?:and|also|then|so|but|it|they|he|she|this|that|these|those)\b", re.I), "does not stand on its own"),
]


# Standards and bodies whose codes a reader knows; every other letters-and-digits code ("PM207") is unexplained in a question
_KNOWN_CODE = re.compile(r"^(?:iso|iec|en|bs|nfpa|ansi|api|osha|ohsas|astm|din|is|sro|ppe)-?\d", re.I)
_CODE = re.compile(r"\b[A-Za-z]{1,6}\d{2,}[A-Za-z]?\b")      # "PM207"; a reference with a hyphen ("PBR-138 B") is a real name
_YES_NO_START = frozenset("can could must should is are was were do does did will would may shall has have am".split())
_WH_START = frozenset("what which who whom whose when where why how".split())


def _squash(text: str) -> str:
    return re.sub(r"[^a-z0-9]", "", text.lower())


def is_yes_no(question: str) -> bool:
    words = question.strip().split()
    return bool(words) and words[0].lower().strip("“\"'") in _YES_NO_START


def wording_problem(question: str, file_name: str | None = None) -> str | None:
    """Why this question would read badly on a welcome screen, or None. ("The HIRM Guidebook" or "PBR-138 B" are fine.)
    It must be a question (ends with "?", one question), and must not use an internal code the reader cannot know: a code is fine
    when it is a known standard or is part of the document's own name. References written with a hyphen (PBR-138 B) are real names and fine."""
    q = question.strip()
    if len(q.split()) < MIN_WORDS or len(q) > MAX_CHARS:
        return "too short or too long"
    if not q.endswith("?") or q.count("?") != 1:
        return "not a question (it must end with a question mark)"
    own = _squash(file_name or "")
    for code in _CODE.findall(q):
        if not _KNOWN_CODE.match(code) and not (own and _squash(code) in own):
            return f"an unexplained code (“{code}”)"
    for pattern, reason in _BAD_WORDING:
        found = pattern.search(q)
        if found:
            return f"{reason} (“{found.group(0).strip()}”)"
    return None


def quality(question: str, score: float) -> float:
    """What makes a candidate better than another that also passed: the reranker score first, then wording a person finds clearer
    (a question word first, not too long, not a yes / no question)."""
    words = question.split()
    bonus = 0.04 if words and words[0].lower() in _WH_START else 0.0
    bonus -= 0.04 if len(words) > 16 else 0.0
    bonus -= 0.03 if is_yes_no(question) else 0.0
    return score + bonus


def yes_no_limit(wanted: int) -> int:
    """At most about one third of a document's questions may be yes / no questions."""
    return max(1, math.ceil(wanted / 3))


def near_duplicate(question: str, others: list[str]) -> bool:
    return any(followups._too_similar(question, other, NEAR_DUPLICATE) for other in others)


# ------------------------------------------------------------------------------------------------ writing

def build_messages(file_name: str, passages: list[str], avoid: list[str], n: int) -> list[dict]:
    """The prompt. Passages are left out (the last first) until it fits the window."""
    shown = [a for a in avoid if a.strip()][-40:]
    avoid_text = ("Questions that already exist (write different ones, not rephrasings):\n" + "\n".join(f"- {a}" for a in shown) + "\n\n") if shown else ""
    system = PARTS["system"].replace("{n}", str(n))
    limit = budget.prompt_limit(budget.reserve_tokens())
    texts = [p.strip()[:PASSAGE_CHARS] for p in passages]
    while True:
        context = "\n\n".join(f"[{i}] {t}" for i, t in enumerate(texts, start=1))
        user = PARTS["user"].replace("{file_name}", file_name).replace("{context}", context).replace("{avoid}", avoid_text).replace("{n}", str(n))
        messages = [{"role": "system", "content": system}, {"role": "user", "content": user}]
        if len(texts) <= 1 or budget.estimate_messages(messages) <= limit:
            return messages
        texts.pop()


def write(file_name: str, passages: list[str], avoid: list[str], n: int) -> list[str]:
    """Up to n candidate questions (no repeat of `avoid`). Raises when the model call fails."""
    raw = llm.chat_text(build_messages(file_name, passages, avoid, n),
                        {"temperature": settings.suggestion_temperature, "num_predict": 60 * n}, timeout=TIMEOUT_SECONDS, no_think=True)
    return followups.clean_suggestions(raw.splitlines(), avoid, n)


# --------------------------------------------------------------------------------------------- checking

def threshold() -> float:
    return max(settings.example_min_score, settings.rerank_min_score)


def verify(question: str, doc_id: int | None) -> dict:
    """{ok, reason, score, found_in}: the question searched like a user's question. With a document the best passage must be from it;
    a general question (doc_id None) only has to be answered well by some document."""
    found = selection.select_chunks(question, owner_user=None, scope=SEARCH_SCOPE)
    if not found.reranked or found.best_rerank is None:
        return {"ok": False, "reason": "no reranker score" + (f" ({found.rerank_note})" if found.rerank_note else ""), "score": None, "found_in": None}
    best_doc = found.report[0]["doc_id"] if found.report else None
    score = float(found.best_rerank)
    if score < threshold():
        return {"ok": False, "reason": f"the search found no clear answer (score {score:.2f}, needs {threshold():.2f})", "score": score, "found_in": best_doc}
    if doc_id is not None and best_doc != doc_id:
        return {"ok": False, "reason": "the best answer comes from another document", "score": score, "found_in": best_doc}
    return {"ok": True, "reason": "", "score": score, "found_in": best_doc}


def _avoid_for(doc_id: int) -> list[str]:
    """Everything a new question of this document must not repeat: the other documents' questions, this document's questions that stay
    (manual, hidden) and every question ever removed from it."""
    store = storage().examples
    keep = [q["question"] for q in store.questions_of(doc_id) if not (q["source"] == "auto" and q["active"])]
    return store.all_questions(exclude_doc=doc_id) + keep + store.removed_questions(doc_id)


def _candidates(file_name: str, passages: list[str], avoid: list[str], n: int, result: Result) -> list[dict]:
    """Write, reject bad wording, and check with the search: the verified questions ({question, score}), best first."""
    verified = []
    for question in write(file_name, passages, avoid, n + EXTRA_CANDIDATES):
        problem = wording_problem(question, file_name)
        if problem:
            result.dropped.append({"question": question, "reason": f"wording: {problem}", "score": None, "found_in": None})
            continue
        verdict = verify(question, result.doc_id)
        if verdict["ok"]:
            verified.append({"question": question, "score": verdict["score"], "quality": quality(question, verdict["score"])})
        else:
            result.dropped.append({"question": question, "reason": verdict["reason"], "score": verdict["score"], "found_in": verdict["found_in"]})
    return sorted(verified, key=lambda c: -c["quality"])


def generate_for_document(doc_id: int) -> Result:
    """Write, check and store the automatic questions of ONE knowledge document (replacing the shown automatic ones). Never raises."""
    result = Result(doc_id)
    try:
        doc = storage().examples.document(doc_id)
        if doc is None or doc["source_type"] != "KNOWLEDGE" or doc["status"] != "READY":
            result.error = "not a READY knowledge-base document"
            return result
        result.file_name = doc["file_name"]
        chunks = storage().examples.eligible_chunks(doc_id)
        if not chunks:
            result.error = "the document has no passage long enough to write questions from"
            return result
        wanted = result.wanted = target_count(doc["file_type"], doc["page_count"], doc["chars"])
        parts = slices(chunks, math.ceil(wanted / BATCH_QUESTIONS))
        avoid = _avoid_for(doc_id)
        by_part: list[list[dict]] = [[] for _ in parts]
        kept: list[dict] = []
        for round_number in range(ROUNDS):
            if len(kept) >= wanted:
                break
            missing = wanted - len(kept)
            for i, part in enumerate(parts):
                share = max(1, math.ceil(missing / len(parts)))
                tried = avoid + [k["question"] for k in kept] + [d["question"] for d in result.dropped] + [c["question"] for c in by_part[i]]
                by_part[i] += _candidates(doc["file_name"], spread(part, PASSAGES, round_number), tried, share, result)
                by_part[i].sort(key=lambda c: -c["quality"])          # the best of the slice first, not the first that passed
            kept = _choose(by_part, wanted, avoid)
        result.kept = kept
        chosen = {k["question"] for k in kept}
        for part in by_part:
            for c in part:
                if c["question"] not in chosen:
                    result.dropped.append({"question": c["question"], "reason": f"more than {wanted} for this document or a repeat", "score": c["score"], "found_in": doc_id})
        storage().examples.replace_auto(doc_id, [{"question": k["question"], "language": "en", "score": k["score"]} for k in kept])
    except Exception as exc:        # a model or database problem: logged, the document simply has no examples
        result.error = f"{type(exc).__name__}: {exc}"
        _log(f"[examples] WARNING: {result.file_name or doc_id}: {result.error}")
    return result


def _choose(by_part: list[list[dict]], wanted: int, avoid: list[str]) -> list[dict]:
    """Up to `wanted` questions, taking the best of each slice of the document in turn (so the whole document is covered), no near repeats."""
    chosen: list[dict] = []
    yes_no = 0
    cursor = [0] * len(by_part)
    while len(chosen) < wanted and any(cursor[i] < len(by_part[i]) for i in range(len(by_part))):
        for i, part in enumerate(by_part):
            while cursor[i] < len(part) and len(chosen) < wanted:
                candidate = part[cursor[i]]
                cursor[i] += 1
                if is_yes_no(candidate["question"]) and yes_no >= yes_no_limit(wanted):
                    continue                                        # about one third of the questions at most
                if not near_duplicate(candidate["question"], avoid + [c["question"] for c in chosen]):
                    chosen.append(candidate)
                    yes_no += is_yes_no(candidate["question"])
                    break
    return chosen


def replace_one(question_id: int) -> dict | None:
    """Remove ONE automatic question (it is remembered as removed) and write one new verified question for the same document, different
    from all its questions and from everything removed before. Returns the new question's row, or None when no good one was found."""
    store = storage().examples
    old = store.get(question_id)
    if old is None or old["source"] != "auto" or old["doc_id"] is None:
        raise ValueError("only an automatic question of a document can be replaced")
    doc_id = old["doc_id"]
    store.delete(question_id)                               # remembered, so it never comes back
    doc = store.document(doc_id)
    chunks = store.eligible_chunks(doc_id) if doc else []
    if not doc or not chunks:
        return None
    result = Result(doc_id, doc["file_name"])
    wanted = target_count(doc["file_type"], doc["page_count"], doc["chars"])
    parts = slices(chunks, math.ceil(wanted / BATCH_QUESTIONS))
    avoid = _avoid_for(doc_id) + [q["question"] for q in store.questions_of(doc_id) if q["source"] == "auto" and q["active"]]
    order = random.sample(range(len(parts)), len(parts))
    for attempt, i in enumerate(order[:2]):                 # a different part of the document each time
        try:
            found = _candidates(doc["file_name"], spread(parts[i], PASSAGES, attempt), avoid + [d["question"] for d in result.dropped], 2, result)
        except Exception as exc:
            _log(f"[examples] WARNING: replacing a question of {doc['file_name']}: {type(exc).__name__}: {exc}")
            return None
        shown = [q["question"] for q in store.questions_of(doc_id) if q["active"]]
        room = sum(map(is_yes_no, shown)) < yes_no_limit(max(wanted, len(shown) + 1))
        for candidate in found:
            if is_yes_no(candidate["question"]) and not room:
                continue
            if not near_duplicate(candidate["question"], avoid):
                new_id = store.add(doc_id, candidate["question"], "auto", True, candidate["score"])
                return store.get(new_id)
    return None


# ----------------------------------------------------------------------------------- the background thread

_jobs: queue.Queue = queue.Queue()
_pending: set[int] = set()
_lock = threading.Lock()
_thread: threading.Thread | None = None


def _run() -> None:
    while True:
        doc_id = _jobs.get()
        try:
            result = generate_for_document(doc_id)
            _log(f"[examples] {result.file_name or doc_id}: kept {len(result.kept)} of {result.wanted}, dropped {len(result.dropped)}"
                 + (f", {result.error}" if result.error else ""))
        except Exception as exc:
            _log(f"[examples] unexpected error for document {doc_id}: {exc}")
        finally:
            with _lock:
                _pending.discard(doc_id)
            _jobs.task_done()


def schedule(doc_id: int) -> bool:
    """Write the questions of this document in the background (nothing happens when EXAMPLES_ENABLED is false)."""
    global _thread
    if not settings.examples_enabled:
        return False
    with _lock:
        if doc_id in _pending:
            return False
        _pending.add(doc_id)
        if _thread is None or not _thread.is_alive():
            _thread = threading.Thread(target=_run, name="example-questions", daemon=True)
            _thread.start()
    _jobs.put(doc_id)
    return True


def schedule_missing() -> int:
    """Queue every READY knowledge document that has no automatic question yet. Returns how many."""
    return sum(1 for d in storage().examples.documents_without_questions() if schedule(d["doc_id"]))


# --------------------------------------------------------------------------------------------- showing

def pick(items: list[dict], count: int = WELCOME_COUNT, rng: random.Random | None = None) -> list[dict]:
    """`count` questions at random, as many different documents as possible (one per document first, then a second round, ...)."""
    rng = rng or random
    by_doc: dict = {}
    for item in items:
        by_doc.setdefault(item["doc_id"], []).append(item)
    for questions in by_doc.values():
        rng.shuffle(questions)
    docs = list(by_doc)
    rng.shuffle(docs)
    chosen: list[dict] = []
    while len(chosen) < count and any(by_doc.values()):
        for doc in docs:
            if by_doc[doc] and len(chosen) < count:
                chosen.append(by_doc[doc].pop())
    return chosen


def welcome(rng: random.Random | None = None) -> list[dict]:
    """The questions for a new chat's welcome screen: [{id, text}] (fewer than 4 when the pool is small; the browser fills up)."""
    if not settings.examples_enabled:
        return []
    return [{"id": q["id"], "text": q["text"]} for q in pick(storage().examples.active_for_welcome(), WELCOME_COUNT, rng)]


# ------------------------------------------------------------------------------------- the administrator's changes

class QuestionError(ValueError):
    """The typed question cannot be saved (the message says why)."""


def check_typed(question: str, doc_id: int | None) -> tuple[str, int | None, dict]:
    """(the cleaned question, its document, the verification). Raises QuestionError for an empty / absurd question or a wrong document."""
    text = " ".join((question or "").split())
    if len(text) < 5 or len(text) > MAX_CHARS:
        raise QuestionError(f"Write a question of 5 to {MAX_CHARS} characters.")
    if doc_id is not None:
        doc = storage().examples.document(doc_id)
        if doc is None or doc["source_type"] != "KNOWLEDGE" or doc["status"] != "READY":
            raise QuestionError("Choose a document of the knowledge base that is ready.")
    return text, doc_id, verify(text, doc_id)
