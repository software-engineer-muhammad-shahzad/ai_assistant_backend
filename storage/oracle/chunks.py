"""Oracle: vector search (VECTOR_DISTANCE) and keyword search (Oracle Text CONTAINS / SCORE) over the chunks."""
from __future__ import annotations

import logging
from datetime import datetime, timezone

import oracledb

from backend.storage.base import ChunkSearch
from backend.storage.keywords import search_terms
from backend.storage.oracle import tables as T
from backend.storage.oracle.connection import get_connection

logger = logging.getLogger("rag.search")


def _access_filter(owner_user: str | None, binds: dict, scope: dict | None = None) -> str:
    """READY documents; KNOWLEDGE always; USER_UPLOAD only for their owner.

    `scope` is the allowed-document filter of the chat's selection: {"knowledge": "all" | [ids] | None,
    "uploads": "all" | [ids] | None} (None = nothing from that source; no scope = both "all"). Uploads are only ever the
    owner's own (nothing at all without an owner). A scope can only make the search smaller, never reach a document
    the user may not read. The same filter is used by the vector and the keyword search."""
    # expires_at is UTC; an expired user document is never used (even before the cleanup job removes it)
    binds["now_utc"] = datetime.now(timezone.utc).replace(tzinfo=None)
    scope = scope or {"knowledge": "all", "uploads": "all"}
    allowed = []
    knowledge, uploads = scope.get("knowledge"), scope.get("uploads")
    if knowledge is not None:
        part = "d.source_type = 'KNOWLEDGE'"
        if knowledge != "all":
            part += " AND d.doc_id IN (" + _in_list("kd", knowledge, binds) + ")"
        allowed.append(f"({part})")
    if uploads is not None and owner_user is not None:
        part = "d.source_type = 'USER_UPLOAD' AND d.owner_user = :owner_user"
        binds["owner_user"] = owner_user
        if uploads != "all":
            part += " AND d.doc_id IN (" + _in_list("ud", uploads, binds) + ")"
        allowed.append(f"({part})")
    return ("d.status = 'READY' AND (d.expires_at IS NULL OR d.expires_at > :now_utc) AND ("
            + (" OR ".join(allowed) or "1 = 0") + ")")


def _in_list(prefix: str, ids: list[int], binds: dict) -> str:
    """:prefix0, :prefix1 ... for an IN list (an empty list matches nothing)."""
    if not ids:
        return "NULL"
    names = []
    for i, value in enumerate(ids):
        binds[f"{prefix}{i}"] = int(value)
        names.append(f":{prefix}{i}")
    return ", ".join(names)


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
    """A SAFE Oracle Text query, or None if no usable word is left.

    Every word is wrapped in braces {word}: inside braces Oracle Text treats it as
    plain text, so words such as AND, OR, NEAR, ABOUT or characters such as ? ( ) $
    cannot break the query. Words are joined with ACCUM, which ranks a chunk higher
    the more of the words it contains.
        "what are the source of noise?"  ->  {source} ACCUM {noise}
    """
    terms = search_terms(question)
    if not terms:
        return None
    return " ACCUM ".join("{" + term + "}" for term in terms)


class OracleChunkSearch(ChunkSearch):
    def texts(self, chunk_ids) -> dict[int, str]:
        found: dict[int, str] = {}
        ids = sorted({int(i) for i in chunk_ids})
        with get_connection() as conn:
            with conn.cursor() as cur:
                for at in range(0, len(ids), 500):
                    part = ids[at:at + 500]
                    names = ", ".join(f":i{n}" for n in range(len(part)))
                    cur.execute(f"SELECT chunk_id, chunk_text FROM {T.CHUNKS} WHERE chunk_id IN ({names})",
                                {f"i{n}": v for n, v in enumerate(part)})
                    for chunk_id, text in cur.fetchall():
                        found[int(chunk_id)] = text or ""
        return found

    def get_chunk(self, doc_id, chunk_index, query_vector) -> dict | None:
        sql = f"""
            SELECT c.chunk_id, c.doc_id, d.file_name, c.page_number, c.chunk_index, c.chunk_text,
                   VECTOR_DISTANCE(c.embedding, :qv, COSINE) AS distance
            FROM {T.CHUNKS} c
            JOIN {T.DOCUMENTS} d ON d.doc_id = c.doc_id
            WHERE c.doc_id = :doc_id AND c.chunk_index = :chunk_index AND d.status = 'READY'
        """
        with get_connection() as conn:
            with conn.cursor() as cur:
                cur.setinputsizes(qv=oracledb.DB_TYPE_VECTOR)
                cur.execute(sql, {"qv": query_vector, "doc_id": doc_id, "chunk_index": chunk_index})
                row = cur.fetchone()
        return _to_dict(row) if row else None

    def vector_search(self, query_vector, top_k, owner_user, scope=None) -> list[dict]:
        binds: dict = {"qv": query_vector, "k": top_k}
        access = _access_filter(owner_user, binds, scope)
        sql = f"""
            SELECT c.chunk_id,
                   c.doc_id,
                   d.file_name,
                   c.page_number,
                   c.chunk_index,
                   c.chunk_text,
                   VECTOR_DISTANCE(c.embedding, :qv, COSINE) AS distance
            FROM {T.CHUNKS} c
            JOIN {T.DOCUMENTS} d ON d.doc_id = c.doc_id
            WHERE {access}
            ORDER BY distance
            FETCH FIRST :k ROWS ONLY
        """
        with get_connection() as conn:
            with conn.cursor() as cur:
                cur.setinputsizes(qv=oracledb.DB_TYPE_VECTOR)
                cur.execute(sql, binds)
                rows = cur.fetchall()
        return [_to_dict(row) for row in rows]

    def similarities(self, chunk_ids, query_vector) -> dict[int, float]:
        binds: dict = {"qv": query_vector}
        names = []
        for i, chunk_id in enumerate(chunk_ids):
            binds[f"id{i}"] = chunk_id
            names.append(f":id{i}")
        sql = (
            "SELECT chunk_id, VECTOR_DISTANCE(embedding, :qv, COSINE) "
            f"FROM {T.CHUNKS} WHERE chunk_id IN ({', '.join(names)})"
        )
        with get_connection() as conn:
            with conn.cursor() as cur:
                cur.setinputsizes(qv=oracledb.DB_TYPE_VECTOR)
                cur.execute(sql, binds)
                return {int(cid): round(1 - float(dist), 3) for cid, dist in cur.fetchall()}

    def keyword_query(self, question) -> str | None:
        return build_text_query(question)

    def document_chunks(self, doc_id) -> list[dict]:
        with get_connection() as conn:
            with conn.cursor() as cur:
                cur.execute(
                    f"SELECT page_number, chunk_index, chunk_text FROM {T.CHUNKS} WHERE doc_id = :d "
                    "ORDER BY chunk_index", {"d": doc_id})
                return [{"page_number": int(p) if p is not None else None, "chunk_index": int(i), "chunk_text": t or ""}
                        for p, i, t in cur.fetchall()]

    def keyword_search(self, question, top_k, owner_user, scope=None) -> list[dict]:
        text_query = build_text_query(question)
        if text_query is None:
            return []

        binds: dict = {"q": text_query, "k": top_k}
        access = _access_filter(owner_user, binds, scope)
        sql = f"""
            SELECT c.chunk_id,
                   c.doc_id,
                   d.file_name,
                   c.page_number,
                   c.chunk_index,
                   c.chunk_text,
                   SCORE(1) AS keyword_score
            FROM {T.CHUNKS} c
            JOIN {T.DOCUMENTS} d ON d.doc_id = c.doc_id
            WHERE CONTAINS(c.chunk_text, :q, 1) > 0
              AND {access}
            ORDER BY SCORE(1) DESC, c.chunk_id
            FETCH FIRST :k ROWS ONLY
        """
        try:
            with get_connection() as conn:
                with conn.cursor() as cur:
                    cur.execute(sql, binds)
                    rows = cur.fetchall()
        except Exception as exc:
            logger.error("Keyword search failed (%s); continuing with vector search only. Query: %s",
                         str(exc).splitlines()[0][:200], text_query)
            return []

        return [
            {
                "chunk_id": int(chunk_id),
                "doc_id": int(doc_id),
                "file_name": file_name,
                "page_number": int(page_number) if page_number is not None else None,
                "chunk_index": int(chunk_index),
                "chunk_text": chunk_text,
                "keyword_score": round(float(score), 1),
                "keyword_rank": rank,
            }
            for rank, (chunk_id, doc_id, file_name, page_number, chunk_index, chunk_text, score)
            in enumerate(rows, start=1)
        ]
