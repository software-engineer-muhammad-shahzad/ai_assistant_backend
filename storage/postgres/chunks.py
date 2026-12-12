"""PostgreSQL: vector search (pgvector, cosine) and keyword search (tsvector + websearch_to_tsquery) over the chunks.

One allowed-document filter is applied to both searches. The keyword rank is ts_rank_cd(..., 32) = rank / (rank + 1):
a number between 0 and 1 (the gate for it: PG_KEYWORD_MIN_RANK, see backend/.env.example).
"""
from __future__ import annotations

import logging

from backend.storage.base import ChunkSearch
from backend.storage.keywords import search_terms
from backend.storage.postgres.connection import transaction
from backend.storage.postgres.documents import vector_of

logger = logging.getLogger("rag.search")

EF_SEARCH_MIN, EF_SEARCH_MAX = 40, 1000      # hnsw.ef_search = max(40, k * 4), at most what pgvector allows
RANK_NORMALIZATION = 32                       # ts_rank_cd: rank / (rank + 1)
TRIGRAM_MIN_WORD = 4                          # shorter words match too much by chance
TRIGRAM_THRESHOLD = 0.45                      # word_similarity: "utiliaiton" still finds "utilization"


def _access_filter(owner_user: str | None, params: dict, scope: dict | None = None) -> str:
    """READY documents; KNOWLEDGE always; USER_UPLOAD only for their owner.

    `scope` is the allowed-document filter of the chat's selection: {"knowledge": "all" | [ids] | None,
    "uploads": "all" | [ids] | None} (None = nothing from that source; no scope = both "all"). Uploads are only ever the
    owner's own (nothing at all without an owner). An expired upload is never searched, even before the daily clean-up
    removes it. The same filter is used by the vector and the keyword search."""
    scope = scope or {"knowledge": "all", "uploads": "all"}
    allowed = []
    knowledge, uploads = scope.get("knowledge"), scope.get("uploads")
    if knowledge is not None:
        part = "d.source_type = 'KNOWLEDGE'"
        if knowledge != "all":
            params["kd"] = [int(i) for i in knowledge]
            part += " AND d.doc_id = ANY(%(kd)s::bigint[])"
        allowed.append(f"({part})")
    if uploads is not None and owner_user is not None:
        params["owner_user"] = owner_user
        part = "d.source_type = 'USER_UPLOAD' AND d.owner_user = %(owner_user)s"
        if uploads != "all":
            params["ud"] = [int(i) for i in uploads]
            part += " AND d.doc_id = ANY(%(ud)s::bigint[])"
        allowed.append(f"({part})")
    return ("d.status = 'READY' AND (d.expires_at IS NULL OR d.expires_at > now()) AND ("
            + (" OR ".join(allowed) or "false") + ")")


def _to_dict(row) -> dict:
    chunk_id, doc_id, file_name, page_number, chunk_index, chunk_text, distance = row
    return {
        "chunk_id": int(chunk_id),
        "doc_id": int(doc_id),
        "file_name": file_name,
        "page_number": int(page_number) if page_number is not None else None,
        "chunk_index": int(chunk_index),
        "chunk_text": chunk_text,
        "similarity": round(1 - float(distance), 3),
    }


def build_text_query(question: str) -> str | None:
    """The websearch_to_tsquery text for the question, or None if no usable word is left.

    The words (letters, digits, hyphens: see storage/keywords.py) are joined with `or`: a chunk that has any of them is a
    candidate and the ones with more of the words rank higher. Stop words such as "or" and "and"
    are removed from the words, so the keyword `or` is always ours. A code such as CAL-GD-2026-0457 stays ONE word
    (websearch_to_tsquery matches it as a phrase of its parts).
        "what are the source of noise?"  ->  source or noise
    """
    terms = search_terms(question)
    return " or ".join(terms) if terms else None


class PostgresChunkSearch(ChunkSearch):
    def texts(self, chunk_ids) -> dict[int, str]:
        ids = sorted({int(i) for i in chunk_ids})
        if not ids:
            return {}
        with transaction() as conn:
            rows = conn.execute("SELECT chunk_id, chunk_text FROM document_chunks WHERE chunk_id = ANY(%s::bigint[])", (ids,)).fetchall()
        return {int(i): text or "" for i, text in rows}

    def document_chunks(self, doc_id) -> list[dict]:
        with transaction() as conn:
            rows = conn.execute("SELECT page_number, chunk_index, chunk_text FROM document_chunks WHERE doc_id = %s "
                                "ORDER BY chunk_index", (doc_id,)).fetchall()
        return [{"page_number": int(p) if p is not None else None, "chunk_index": int(i), "chunk_text": t or ""}
                for p, i, t in rows]

    def get_chunk(self, doc_id, chunk_index, query_vector) -> dict | None:
        with transaction() as conn:
            row = conn.execute(
                "SELECT c.chunk_id, c.doc_id, d.file_name, c.page_number, c.chunk_index, c.chunk_text, "
                "(c.embedding <=> %(qv)s) AS distance FROM document_chunks c JOIN documents d ON d.doc_id = c.doc_id "
                "WHERE c.doc_id = %(doc)s AND c.chunk_index = %(idx)s AND d.status = 'READY'",
                {"qv": vector_of(query_vector), "doc": doc_id, "idx": chunk_index}).fetchone()
        return _to_dict(row) if row else None

    def vector_search(self, query_vector, top_k, owner_user, scope=None) -> list[dict]:
        params: dict = {"qv": vector_of(query_vector), "k": top_k}
        access = _access_filter(owner_user, params, scope)
        sql = (
            "SELECT c.chunk_id, c.doc_id, d.file_name, c.page_number, c.chunk_index, c.chunk_text, "
            "(c.embedding <=> %(qv)s) AS distance "
            "FROM document_chunks c JOIN documents d ON d.doc_id = c.doc_id "
            f"WHERE {access} ORDER BY c.embedding <=> %(qv)s LIMIT %(k)s")
        ef_search = min(EF_SEARCH_MAX, max(EF_SEARCH_MIN, int(top_k) * 4))
        with transaction() as conn:
            # a filter on top of the HNSW index must not leave the result short: keep scanning until k rows pass (pgvector 0.8)
            conn.execute("SELECT set_config('hnsw.iterative_scan', 'relaxed_order', true), "
                         "set_config('hnsw.ef_search', %s, true)", (str(ef_search),))
            rows = conn.execute(sql, params).fetchall()
        return [_to_dict(row) for row in rows]

    def similarities(self, chunk_ids, query_vector) -> dict[int, float]:
        ids = [int(i) for i in chunk_ids]
        if not ids:
            return {}
        with transaction() as conn:
            rows = conn.execute(
                "SELECT chunk_id, (embedding <=> %(qv)s) FROM document_chunks WHERE chunk_id = ANY(%(ids)s::bigint[])",
                {"qv": vector_of(query_vector), "ids": ids}).fetchall()
        return {int(cid): round(1 - float(dist), 3) for cid, dist in rows}

    def trigram_search(self, question, top_k, owner_user, scope=None) -> list[dict]:
        terms = [t for t in search_terms(question) if len(t) >= TRIGRAM_MIN_WORD]
        if not terms:
            return []
        params: dict = {"terms": terms, "k": top_k}
        access = _access_filter(owner_user, params, scope)
        # A chunk scores the similarity of each word it (nearly) has, weighted by how rare the word is.
        sql = (
            "WITH hits AS (SELECT t.term, c.chunk_id, word_similarity(t.term, c.chunk_text) AS s "
            "FROM unnest(%(terms)s::text[]) AS t(term) "
            "JOIN document_chunks c ON c.chunk_text %%> t.term "
            f"JOIN documents d ON d.doc_id = c.doc_id WHERE {access}), "
            "weights AS (SELECT term, ln(1 + (SELECT count(*) FROM document_chunks)::float8 / count(*)) AS w "
            "FROM hits GROUP BY term), "
            "best AS (SELECT h.chunk_id, sum(h.s * w.w) AS score FROM hits h JOIN weights w USING (term) "
            "GROUP BY h.chunk_id ORDER BY score DESC, h.chunk_id LIMIT %(k)s) "
            "SELECT c.chunk_id, c.doc_id, d.file_name, c.page_number, c.chunk_index, c.chunk_text "
            "FROM best b JOIN document_chunks c ON c.chunk_id = b.chunk_id JOIN documents d ON d.doc_id = c.doc_id "
            "ORDER BY b.score DESC, c.chunk_id")
        try:
            with transaction() as conn:
                conn.execute("SELECT set_config('pg_trgm.word_similarity_threshold', %s, true)", (str(TRIGRAM_THRESHOLD),))
                rows = conn.execute(sql, params).fetchall()
        except Exception as exc:
            logger.error("Typo-tolerant search failed (%s); continuing without it. Has sql/postgres/12_trigram.sql "
                         "been run?", str(exc).splitlines()[0][:200])
            return []
        return [{"chunk_id": int(chunk_id), "doc_id": int(doc_id), "file_name": file_name,
                 "page_number": int(page) if page is not None else None, "chunk_index": int(index),
                 "chunk_text": text, "trigram_rank": position}
                for position, (chunk_id, doc_id, file_name, page, index, text) in enumerate(rows, start=1)]

    def keyword_query(self, question) -> str | None:
        return build_text_query(question)

    def keyword_search(self, question, top_k, owner_user, scope=None) -> list[dict]:
        text_query = build_text_query(question)
        if text_query is None:
            return []
        params: dict = {"q": text_query, "k": top_k}
        access = _access_filter(owner_user, params, scope)
        sql = (
            "SELECT c.chunk_id, c.doc_id, d.file_name, c.page_number, c.chunk_index, c.chunk_text, "
            f"ts_rank_cd(c.chunk_tsv, tsq.query, {RANK_NORMALIZATION}) AS rank "
            "FROM document_chunks c JOIN documents d ON d.doc_id = c.doc_id, "
            "websearch_to_tsquery('simple', %(q)s) AS tsq(query) "
            f"WHERE c.chunk_tsv @@ tsq.query AND {access} ORDER BY rank DESC, c.chunk_id LIMIT %(k)s")
        try:
            with transaction() as conn:
                rows = conn.execute(sql, params).fetchall()
        except Exception as exc:
            logger.error("Keyword search failed (%s); continuing with vector search only. Query: %s",
                         str(exc).splitlines()[0][:200], text_query)
            return []
        return [
            {"chunk_id": int(chunk_id), "doc_id": int(doc_id), "file_name": file_name,
             "page_number": int(page) if page is not None else None, "chunk_index": int(index),
             "chunk_text": text, "keyword_score": round(float(rank), 3), "keyword_rank": position}
            for position, (chunk_id, doc_id, file_name, page, index, text, rank) in enumerate(rows, start=1)
        ]
