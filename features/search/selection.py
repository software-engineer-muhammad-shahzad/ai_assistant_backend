"""Choose which chunks are sent to the chat model.

    selection = select_chunks("what are the source of noise?")
    selection.chunks    # the chunks for the prompt, in reading order
    selection.report    # every candidate that was looked at, with the decision taken

The search is chosen by SEARCH_MODE: "vector", "keyword" (full-text search) or "hybrid"
(both, merged with Reciprocal Rank Fusion). Settings are in backend/core/config.py and
come from backend/.env.

Rules:
 1. Fetch SEARCH_TOP_K candidates (vector and/or keyword search).
 2. Answer only if the best vector similarity is >= MIN_SIMILARITY, OR the top
    keyword score is >= the keyword gate (PG_KEYWORD_MIN_RANK). (The second part lets exact-term
    questions - acronyms, codes - through even when the vector similarity is low.)
 3. Keep a candidate if its vector similarity is >= best vector similarity -
    RELATIVE_GAP (and not below MIN_SIMILARITY), OR it is one of the best
    KEYWORD_KEEP_TOP keyword hits.
 4. Neighbour rule: also add the chunk right after the best kept one (same
    document, chunk_index + 1), because answers often continue there.
 5. Order by rrf score and cut to MAX_CHUNKS (the best chunk and its neighbour
    are always the last to be cut), then order the final chunks by document and
    chunk_index so the text reads naturally.
"""
from __future__ import annotations

import logging
import time
from dataclasses import dataclass, field

from backend.core.config import settings
from backend.core.embeddings import embed_query
from backend.features.search import rerank
from backend.features.search.search import get_chunk, search_by_mode

logger = logging.getLogger("rag.selection")

KEPT = "KEPT"
DROPPED = "DROPPED"
NEIGHBOUR = "NEIGHBOUR"
EPS = 1e-9


@dataclass
class Selection:
    chunks: list[dict] = field(default_factory=list)   # final chunks, reading order
    report: list[dict] = field(default_factory=list)   # all candidates + decision + reason
    mode: str = "hybrid"
    english_query: str | None = None                   # the translated query, when one was used
    best_vector: float | None = None                   # best vector similarity found
    top_keyword: float | None = None                   # best keyword score found
    answers_because: str | None = None                 # "vector", "keyword", "vector+keyword" or None
    cutoff: float | None = None                        # lowest vector similarity that is kept
    fetched: int = 0                                   # candidates found by the search
    timings: dict = field(default_factory=dict)        # milliseconds per stage
    reranked: bool = False                             # True: the reranker ordered and chose the chunks
    best_rerank: float | None = None                   # best reranker score (0 to 1) among the candidates
    second_chance: dict | None = None                  # set by features/chat/second_chance.py
    rerank_note: str | None = None                     # why the reranker was not used (fell back to the normal ranking)


def _key(chunk: dict) -> tuple[int, int]:
    return chunk["doc_id"], chunk["chunk_index"]


def _ms(start: float) -> float:
    return round((time.perf_counter() - start) * 1000, 1)


def fuse(lists: list[list[dict]]) -> list[dict]:
    """Merge the candidate lists of several searches (the original question and its English
    query) with Reciprocal Rank Fusion: score = sum of 1 / (RRF_K + position in each list).

    A chunk found by more than one search keeps its BEST vector similarity, best keyword
    score and best ranks, so MIN_SIMILARITY and the keyword rules see the best of both.
    """
    by_id: dict[int, dict] = {}
    for candidates in lists:
        for position, cand in enumerate(candidates, start=1):
            fused = 1.0 / (settings.rrf_k + position)
            seen = by_id.get(cand["chunk_id"])
            if seen is None:
                by_id[cand["chunk_id"]] = dict(cand, rrf_score=fused)
                continue
            seen["rrf_score"] += fused
            for key, better in (("vector_similarity", max), ("keyword_score", max),
                                ("vector_rank", min), ("keyword_rank", min), ("trigram_rank", min)):
                a, b = seen.get(key), cand.get(key)
                seen[key] = b if a is None else a if b is None else better(a, b)
    for cand in by_id.values():
        cand["rrf_score"] = round(cand["rrf_score"], 6)
    return sorted(by_id.values(),
                  key=lambda c: (-c["rrf_score"], -(c["vector_similarity"] or 0.0), c["chunk_id"]))


def select_chunks(
    question: str, owner_user: str | None = None, english_query: str | None = None,
    scope: dict | None = None, relaxed: bool = False,
) -> Selection:
    """The chunks for the chat model. With RERANK_ENABLED the reranker chooses them (see _select_reranked); if it cannot
    be used (model missing, an error) the normal rules below run instead, a warning is logged and /api/health shows it.
    One attached document (`relaxed`) never uses the reranker."""
    note = None
    if settings.rerank_enabled and not relaxed:
        try:
            return _select_reranked(question, owner_user, english_query, scope)
        except rerank.RerankError as exc:
            note = str(exc)
            rerank.mark_failed(note)
            logger.warning("reranker not used, normal ranking instead: %s", note)
            print(f"[search] WARNING: reranker failed ({note}); using the normal ranking for this question", flush=True)
    result = _select_classic(question, owner_user, english_query, scope, relaxed)
    result.rerank_note = note
    return result


def _fetch(question: str, owner_user: str | None, english_query: str | None, scope: dict | None, top_k: int,
           timings: dict) -> tuple[list[dict], list[float]]:
    """The merged candidates of the search(es) (original question, plus the English query) and the vector used for the neighbour."""
    mode = settings.search_mode
    t = time.perf_counter()
    query_vector = embed_query(question)  # embedded once, used by every step
    timings["embed"] = _ms(t)
    candidates = search_by_mode(question, top_k, mode, owner_user, query_vector, timings, scope)
    if english_query:
        t = time.perf_counter()
        english_vector = embed_query(english_query)
        timings["embed"] += _ms(t)
        try:
            second = search_by_mode(english_query, top_k, mode, owner_user, english_vector, {}, scope)
        except Exception as exc:   # the original question's results are still usable
            logger.error("Search with the English query failed: %s", exc)
            second = []
        t = time.perf_counter()
        candidates = fuse([candidates, second])
        timings["fuse"] = _ms(t)
        query_vector = english_vector   # used for the neighbour chunk's similarity below
    return candidates, query_vector


def _neighbour_of(anchor: dict, kept: list[dict], rows: list[dict], query_vector, timings: dict) -> dict | None:
    """Rule 4: the chunk right after the best kept one (same document, chunk_index + 1). Appended to `rows` when fetched."""
    neighbour_key = (anchor["doc_id"], anchor["chunk_index"] + 1)
    if any(_key(row) == neighbour_key for row in kept):
        return None
    neighbour = next((row for row in rows if _key(row) == neighbour_key), None)
    if neighbour is None:  # not among the candidates: fetch it from the database
        t = time.perf_counter()
        try:
            fetched = get_chunk(*neighbour_key, query_vector)
        except Exception as exc:  # the answer is still possible without the neighbour
            logger.error("Could not fetch the neighbour chunk: %s", exc)
            fetched = None
        timings["neighbour"] = _ms(t)
        if fetched is not None:
            neighbour = {
                "chunk_id": fetched["chunk_id"], "doc_id": fetched["doc_id"],
                "file_name": fetched["file_name"], "page_number": fetched["page_number"],
                "chunk_index": fetched["chunk_index"], "chunk_text": fetched["chunk_text"],
                "vector_similarity": fetched["similarity"], "vector_rank": None,
                "keyword_score": None, "keyword_rank": None, "rrf_score": 0.0,
                "decision": "", "reason": "", "extra": True,  # extra = not a search result
            }
            rows.append(neighbour)
    if neighbour is not None:
        neighbour["decision"], neighbour["reason"] = NEIGHBOUR, "next chunk after the best result"
    return neighbour


def _final(result: Selection, kept: list[dict], rows: list[dict], query_vector, timings: dict) -> None:
    """Rules 4 and 5: add the neighbour of the best kept chunk, cut to MAX_CHUNKS, reading order."""
    anchor = kept[0]
    neighbour = _neighbour_of(anchor, kept, rows, query_vector, timings)
    ordered = [anchor] + ([neighbour] if neighbour is not None else []) + kept[1:]
    chosen = ordered[: max(1, settings.max_chunks)]
    for row in ordered[len(chosen):]:
        row["decision"], row["reason"] = DROPPED, "over MAX_CHUNKS"
    chosen.sort(key=_key)
    result.chunks = [
        {**{k: v for k, v in row.items() if k not in ("decision", "reason", "extra")},
         "similarity": row["vector_similarity"]}
        for row in chosen
    ]


def _select_reranked(question: str, owner_user: str | None, english_query: str | None, scope: dict | None) -> Selection:
    """The search returns RERANK_CANDIDATES candidates; the reranker scores each against the question (the English query when
    there is one); the best RERANK_TOP_K are kept (at most RERANK_MAX_PER_DOC from one document when that is set); the neighbour
    rule and MAX_CHUNKS apply as before. A best score below RERANK_MIN_SCORE means nothing is sent ("not found")."""
    started = time.perf_counter()
    question = question.strip()
    timings: dict = {}
    pool = max(settings.search_top_k, settings.rerank_candidates)
    candidates, query_vector = _fetch(question, owner_user, english_query, scope, pool, timings)
    rows = [dict(c, decision="", reason="") for c in candidates[: settings.rerank_candidates]]
    result = Selection(mode=settings.search_mode, report=rows, fetched=len(rows), timings=timings,
                       english_query=english_query, reranked=True)

    def finish() -> Selection:
        timings["total"] = _ms(started)
        return result

    if not rows:
        return finish()
    vectors = [r["vector_similarity"] for r in rows if r["vector_similarity"] is not None]
    keywords = [r["keyword_score"] for r in rows if r["keyword_score"] is not None]
    result.best_vector = max(vectors) if vectors else None
    result.top_keyword = max(keywords) if keywords else None

    t = time.perf_counter()
    scored = rerank.scores(english_query or question, [r["chunk_text"] for r in rows])
    timings["rerank"] = _ms(t)
    for row, score in zip(rows, scored):
        row["rerank_score"] = round(score, 4)
    rows.sort(key=lambda r: (-r["rerank_score"], -(r["vector_similarity"] or 0.0), r["chunk_id"]))   # the report shows the new order
    result.best_rerank = rows[0]["rerank_score"]

    if result.best_rerank < settings.rerank_min_score:
        for row in rows:
            row["decision"], row["reason"] = DROPPED, "below RERANK_MIN_SCORE"
        return finish()
    result.answers_because = "rerank"

    kept: list[dict] = []
    per_doc: dict[int, int] = {}
    for row in rows:
        limit = settings.rerank_max_per_doc
        if len(kept) >= settings.rerank_top_k:
            row["decision"], row["reason"] = DROPPED, "below RERANK_TOP_K"
        elif limit and per_doc.get(row["doc_id"], 0) >= limit:
            row["decision"], row["reason"] = DROPPED, f"more than {limit} from this document"
        else:
            row["decision"], row["reason"] = KEPT, "reranker top %d" % settings.rerank_top_k
            per_doc[row["doc_id"]] = per_doc.get(row["doc_id"], 0) + 1
            kept.append(row)
    _final(result, kept, rows, query_vector, timings)
    return finish()


def _select_classic(
    question: str, owner_user: str | None = None, english_query: str | None = None,
    scope: dict | None = None, relaxed: bool = False,
) -> Selection:
    """Run the search and apply the selection rules.

    `scope` is the allowed-document filter of the chat's "Search in" selection (see storage ChunkSearch). `relaxed`
    (used when exactly ONE document is selected) skips the minimum-similarity gate: the best MAX_CHUNKS chunks of that document are always sent, so
    the model itself can say that the document does not mention the topic.

    With `english_query` (a translation of an Urdu / mixed question) the search runs for the
    original question AND the English query, and the results are merged before the rules.
    """
    started = time.perf_counter()
    question = question.strip()
    mode = settings.search_mode
    timings: dict = {}

    # 1. Fetch candidates.
    candidates, query_vector = _fetch(question, owner_user, english_query, scope, settings.search_top_k, timings)
    rows = [dict(c, decision="", reason="") for c in candidates]
    result = Selection(mode=mode, report=rows, fetched=len(rows), timings=timings,
                       english_query=english_query)

    def finish() -> Selection:
        timings["total"] = _ms(started)
        return result

    if not rows:
        return finish()

    vectors = [r["vector_similarity"] for r in rows if r["vector_similarity"] is not None]
    keywords = [r["keyword_score"] for r in rows if r["keyword_score"] is not None]
    best_vector = max(vectors) if vectors else None
    top_keyword = max(keywords) if keywords else None
    result.best_vector, result.top_keyword = best_vector, top_keyword

    if relaxed:      # one attached document: no minimum, the best chunks of it go to the model
        chosen = rows[: max(1, settings.max_chunks)]
        for row in rows:
            row["decision"], row["reason"] = (KEPT, "attached document") if row in chosen else (DROPPED, "over MAX_CHUNKS")
        result.answers_because = "scope"
        chosen = sorted(chosen, key=_key)
        result.chunks = [
            {**{k: v for k, v in row.items() if k not in ("decision", "reason", "extra")},
             "similarity": row["vector_similarity"]}
            for row in chosen
        ]
        return finish()

    # 2. Is anything good enough to answer from?
    by_vector = best_vector is not None and best_vector >= settings.min_similarity
    by_keyword = top_keyword is not None and top_keyword >= settings.pg_keyword_min_rank
    if not (by_vector or by_keyword):
        for row in rows:
            row["decision"], row["reason"] = DROPPED, "below minimum"
        return finish()
    result.answers_because = "vector+keyword" if (by_vector and by_keyword) else (
        "vector" if by_vector else "keyword")

    # 3. Keep candidates that are close to the best vector match, or top keyword hits.
    vector_cut = (
        max(best_vector - settings.relative_gap, settings.min_similarity)
        if best_vector is not None else None
    )
    result.cutoff = vector_cut
    kept: list[dict] = []
    for row in rows:  # rows are already in rrf order
        similarity = row["vector_similarity"]
        near_best = (vector_cut is not None and similarity is not None
                     and similarity + EPS >= vector_cut)
        top_keyword_hit = (row["keyword_rank"] is not None
                           and row["keyword_rank"] <= settings.keyword_keep_top)
        if near_best or top_keyword_hit:
            row["decision"] = KEPT
            row["reason"] = (
                "vector + keyword top %d" % settings.keyword_keep_top if near_best and top_keyword_hit
                else "vector within gap" if near_best
                else "keyword top %d" % settings.keyword_keep_top
            )
            kept.append(row)
        else:
            within_gap = (best_vector is not None and similarity is not None
                          and similarity + EPS >= best_vector - settings.relative_gap)
            row["decision"] = DROPPED
            row["reason"] = "below minimum" if within_gap else "below gap"
    if not kept:
        return finish()

    # 4. + 5. The neighbour of the best kept chunk, cut to MAX_CHUNKS, reading order.
    _final(result, kept, rows, query_vector, timings)
    return finish()
