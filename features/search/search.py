"""Search over the indexed chunks: vector, keyword and hybrid.

The database work (vector search, keyword search) is done by the storage layer, storage().chunks
(backend/storage/). This file keeps the question handling and the Reciprocal Rank Fusion merge.

    search_chunks(...)    vector search only (cosine similarity on the embeddings)
    keyword_search(...)   keyword search (PostgreSQL full-text search with a rank)
    search_by_mode(...)   one entry point: mode = "vector" | "keyword" | "hybrid"
                          (hybrid = both, merged with Reciprocal Rank Fusion, RRF)

All of them only look at READY documents. Knowledge base documents are always
included; USER_UPLOAD documents only when owner_user matches the uploader.

Candidates returned by search_by_mode() are dicts with:
    chunk_id, doc_id, file_name, page_number, chunk_index, chunk_text,
    vector_similarity, vector_rank, keyword_score, keyword_rank, rrf_score
(a rank or score is None when that search did not find the chunk).
"""
from __future__ import annotations

import logging
import time

from backend.core.config import SEARCH_MODES, settings
from backend.core.embeddings import embed_query
from backend.storage import storage

logger = logging.getLogger("rag.search")

# ---------------------------------------------------------------- helpers

def _ms(start: float) -> float:
    return round((time.perf_counter() - start) * 1000, 1)


# ------------------------------------------------------------ vector search

def get_chunk(doc_id: int, chunk_index: int, query_vector) -> dict | None:
    """One specific chunk of a READY document (used for the "neighbour" chunk),
    with its similarity to the question. None if it does not exist."""
    return storage().chunks.get_chunk(doc_id, chunk_index, query_vector)


def search_chunks(
    question: str,
    top_k: int = 5,
    owner_user: str | None = None,
    query_vector=None,
    scope: dict | None = None,
) -> list[dict]:
    """Vector search: the chunks most similar to the question, best first.
    `scope` is the allowed-document filter (see storage ChunkSearch); the same one is used for the keyword search.

    Returns dicts with: chunk_id, doc_id, file_name, page_number, chunk_index,
    chunk_text, similarity (1 - cosine distance, 3 decimals).
    Pass query_vector if the question was already embedded (saves one call).
    """
    question = question.strip()
    if not question:
        raise ValueError("The question is empty.")
    if top_k < 1:
        raise ValueError("top_k must be at least 1.")

    if query_vector is None:
        query_vector = embed_query(question)  # array('f'), 1024 floats

    return storage().chunks.vector_search(query_vector, top_k, owner_user, scope)


# ----------------------------------------------------------- keyword search

def build_text_query(question: str) -> str | None:
    """The keyword query the database backend builds for the question (or None if no usable word is
    left). For logs and test scripts."""
    return storage().chunks.keyword_query(question)


def keyword_search(question: str, top_k: int, owner_user: str | None = None, scope: dict | None = None) -> list[dict]:
    """BM25-style keyword search. Best first.

    Returns dicts with: chunk_id, doc_id, chunk_index, file_name, page_number,
    chunk_text, keyword_score (0-100) and keyword_rank (1 = best).
    If there is nothing to search for, or the keyword search fails (for example the text
    index has not been created yet), it returns [] so the chat still works with
    the vector search alone.
    """
    return storage().chunks.keyword_search(question, top_k, owner_user, scope)


# ------------------------------------------------------------ hybrid search

def _new_candidate(chunk: dict) -> dict:
    return {
        "chunk_id": chunk["chunk_id"],
        "doc_id": chunk["doc_id"],
        "file_name": chunk["file_name"],
        "page_number": chunk["page_number"],
        "chunk_index": chunk["chunk_index"],
        "chunk_text": chunk["chunk_text"],
        "vector_similarity": None,
        "vector_rank": None,
        "keyword_score": None,
        "keyword_rank": None,
        "trigram_rank": None,
        "rrf_score": 0.0,
    }


def _merge(vector: list[dict], keyword: list[dict], query_vector, timings: dict,
           trigram: list[dict] | None = None) -> list[dict]:
    """Reciprocal Rank Fusion of the result lists, one candidate per chunk_id.

    rrf = sum over the lists that found the chunk of 1 / (RRF_K + rank).
    Every candidate gets a vector similarity: chunks found only by the keyword
    search are scored with ONE extra query.
    """
    started = time.perf_counter()
    by_id: dict[int, dict] = {}
    for rank, chunk in enumerate(vector, start=1):
        cand = by_id.setdefault(chunk["chunk_id"], _new_candidate(chunk))
        cand["vector_similarity"] = chunk["similarity"]
        cand["vector_rank"] = rank
    for chunk in keyword:
        cand = by_id.setdefault(chunk["chunk_id"], _new_candidate(chunk))
        cand["keyword_score"] = chunk["keyword_score"]
        cand["keyword_rank"] = chunk["keyword_rank"]
    for chunk in trigram or []:
        by_id.setdefault(chunk["chunk_id"], _new_candidate(chunk))["trigram_rank"] = chunk["trigram_rank"]
    merge_ms = _ms(started)

    missing = [cid for cid, cand in by_id.items() if cand["vector_similarity"] is None]
    if missing:
        started = time.perf_counter()
        try:
            similarities = storage().chunks.similarities(missing, query_vector)
        except Exception as exc:  # keep the keyword results usable
            logger.error("Could not compute vector similarity for keyword hits: %s", exc)
            similarities = {}
        for cid in missing:
            by_id[cid]["vector_similarity"] = similarities.get(cid, 0.0)
        timings["fill"] = _ms(started)

    started = time.perf_counter()
    for cand in by_id.values():
        score = 0.0
        if cand["vector_rank"] is not None:
            score += 1.0 / (settings.rrf_k + cand["vector_rank"])
        if cand["keyword_rank"] is not None:
            score += 1.0 / (settings.rrf_k + cand["keyword_rank"])
        if cand["trigram_rank"] is not None:
            score += 1.0 / (settings.rrf_k + cand["trigram_rank"])
        cand["rrf_score"] = round(score, 6)
    merged = sorted(
        by_id.values(),
        key=lambda c: (-c["rrf_score"], -(c["vector_similarity"] or 0.0), c["chunk_id"]),
    )
    timings["merge"] = round(merge_ms + _ms(started), 1)
    return merged


def search_by_mode(
    question: str,
    top_k: int,
    mode: str | None = None,
    owner_user: str | None = None,
    query_vector=None,
    timings: dict | None = None,
    scope: dict | None = None,
) -> list[dict]:
    """Run the vector search, the keyword search or both, and merge the lists.

    `timings` (optional dict) is filled with the milliseconds of each stage:
    embed, vector, keyword, fill (vector scores for keyword-only hits), merge.
    """
    mode = (mode or settings.search_mode).lower()
    if mode not in SEARCH_MODES:
        raise ValueError(f"mode must be one of {', '.join(SEARCH_MODES)}.")
    question = question.strip()
    if not question:
        raise ValueError("The question is empty.")
    timings = timings if timings is not None else {}

    if query_vector is None:
        started = time.perf_counter()
        query_vector = embed_query(question)
        timings["embed"] = _ms(started)

    vector: list[dict] = []
    keyword: list[dict] = []
    if mode in ("vector", "hybrid"):
        started = time.perf_counter()
        vector = search_chunks(question, top_k, owner_user, query_vector, scope)
        timings["vector"] = _ms(started)
    if mode in ("keyword", "hybrid"):
        started = time.perf_counter()
        keyword = keyword_search(question, top_k, owner_user, scope)
        timings["keyword"] = _ms(started)
    trigram: list[dict] = []
    if mode == "hybrid" and settings.trigram_enabled:
        started = time.perf_counter()
        trigram = storage().chunks.trigram_search(question, top_k, owner_user, scope)
        timings["trigram"] = _ms(started)
    return _merge(vector, keyword, query_vector, timings, trigram)
