"""Example questions for the welcome screen, written from the knowledge-base documents.

When a knowledge document is READY, the chat model writes a few questions from some representative passages of it. Each question is then
tried with the normal search (reranker included): it is kept only when the best reranker score is at least EXAMPLE_MIN_SCORE (and
never below RERANK_MIN_SCORE) AND the best passage comes from that same document, so a click on it always gets a real answer from
the document it was written for. A separate background thread does this one document at a time, after indexing: an upload never
waits for it and the answers are not delayed by it more than any other model call.
"""
from __future__ import annotations

import queue
import random
import sys
import threading
from dataclasses import dataclass, field

from backend.core import budget, llm, prompts
from backend.core.config import settings
from backend.features.chat import followups
from backend.features.search import selection
from backend.storage import storage

PARTS = prompts.sections("example_questions.txt", ("system", "user"))
PASSAGES = 5                  # passages of a document the model reads
PASSAGE_CHARS = 900
EXTRA_CANDIDATES = 2          # asked for on top of EXAMPLES_PER_DOCUMENT, because some do not survive the check
TIMEOUT_SECONDS = 240.0
WELCOME_COUNT = 4             # questions on a new chat's welcome screen
SEARCH_SCOPE = {"knowledge": "all", "uploads": None}      # the same documents every user can search


def _log(line: str) -> None:
    encoding = sys.stdout.encoding or "utf-8"
    print(line.encode(encoding, "replace").decode(encoding), flush=True)


@dataclass
class Result:
    doc_id: int
    file_name: str = ""
    kept: list[dict] = field(default_factory=list)       # {question, score}
    dropped: list[dict] = field(default_factory=list)    # {question, reason, score, found_in}
    error: str | None = None


# ------------------------------------------------------------------------------------------------ writing

def build_messages(file_name: str, passages: list[str], avoid: list[str], n: int) -> list[dict]:
    """The prompt. Passages are left out (the last first) until it fits the window."""
    shown = [a for a in avoid if a.strip()][-30:]
    avoid_text = ("Questions that already exist for other documents (write different ones):\n" + "\n".join(f"- {a}" for a in shown) + "\n\n") if shown else ""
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
    """Up to n candidate questions. Raises when the model call fails."""
    raw = llm.chat_text(build_messages(file_name, passages, avoid, n),
                        {"temperature": settings.suggestion_temperature, "num_predict": 60 * n}, timeout=TIMEOUT_SECONDS, no_think=True)
    return followups.clean_suggestions(raw.splitlines(), avoid, n)


# --------------------------------------------------------------------------------------------- checking

def threshold() -> float:
    return max(settings.example_min_score, settings.rerank_min_score)


def verify(question: str, doc_id: int) -> dict:
    """{ok, reason, score, found_in}: the question searched like a user's question."""
    found = selection.select_chunks(question, owner_user=None, scope=SEARCH_SCOPE)
    if not found.reranked or found.best_rerank is None:
        return {"ok": False, "reason": "no reranker score" + (f" ({found.rerank_note})" if found.rerank_note else ""), "score": None, "found_in": None}
    best_doc = found.report[0]["doc_id"] if found.report else None
    score = float(found.best_rerank)
    if score < threshold():
        return {"ok": False, "reason": f"score {score:.2f} below {threshold():.2f}", "score": score, "found_in": best_doc}
    if best_doc != doc_id:
        return {"ok": False, "reason": "the best passage is from another document", "score": score, "found_in": best_doc}
    return {"ok": True, "reason": "", "score": score, "found_in": best_doc}


def generate_for_document(doc_id: int) -> Result:
    """Write, check and store the questions of ONE knowledge document (replacing the ones it had). Never raises."""
    result = Result(doc_id)
    try:
        doc = storage().examples.document(doc_id)
        if doc is None or doc["source_type"] != "KNOWLEDGE" or doc["status"] != "READY":
            result.error = "not a READY knowledge-base document"
            return result
        result.file_name = doc["file_name"]
        passages = storage().examples.sample_chunks(doc_id, PASSAGES)
        if not passages:
            result.error = "the document has no passage long enough to write questions from"
            return result
        wanted = settings.examples_per_document
        candidates = write(doc["file_name"], passages, storage().examples.all_questions(exclude_doc=doc_id), wanted + EXTRA_CANDIDATES)
        checked = []
        for question in candidates:
            verdict = verify(question, doc_id)
            if verdict["ok"]:
                checked.append({"question": question, "score": verdict["score"]})
            else:
                result.dropped.append({"question": question, "reason": verdict["reason"], "score": verdict["score"], "found_in": verdict["found_in"]})
        checked.sort(key=lambda c: -c["score"])
        result.kept = checked[:wanted]
        for extra in checked[wanted:]:
            result.dropped.append({"question": extra["question"], "reason": f"more than {wanted} per document", "score": extra["score"], "found_in": doc_id})
        storage().examples.replace(doc_id, [{"question": k["question"], "language": "en", "score": k["score"]} for k in result.kept])
    except Exception as exc:        # a model or database problem: logged, the document simply has no examples
        result.error = f"{type(exc).__name__}: {exc}"
        _log(f"[examples] WARNING: {result.file_name or doc_id}: {result.error}")
    return result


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
            _log(f"[examples] {result.file_name or doc_id}: kept {len(result.kept)}, dropped {len(result.dropped)}"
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
    """Queue every READY knowledge document that has no question yet. Returns how many."""
    return sum(1 for d in storage().examples.documents_without_questions() if schedule(d["doc_id"]))


# --------------------------------------------------------------------------------------------- showing

def pick(items: list[dict], count: int = WELCOME_COUNT, rng: random.Random | None = None) -> list[dict]:
    """`count` questions at random, as many different documents as possible (one per document first, then a second round, ...)."""
    rng = rng or random
    by_doc: dict[int, list[dict]] = {}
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
