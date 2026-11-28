"""Oracle: the documents table and its chunks (saving, listing, deleting)."""
from __future__ import annotations

from contextlib import contextmanager
from datetime import datetime

import oracledb

from backend.core.config import settings
from backend.storage.base import (LIST_COLUMNS, OWN_COLUMNS, DeletedDocument, DocumentStore, IngestStart)
from backend.storage.errors import StorageFull
from backend.storage.oracle import tables as T
from backend.storage.oracle.connection import get_connection

INSERT_BATCH = 200          # chunks per executemany call
MAX_ERROR_CHARS = 1000      # what is stored in documents.error_message


@contextmanager
def _storage_limit():
    """ORA-12954 (Oracle Free: the 12 GB data limit is reached, also when it comes up inside an Oracle Text
    index update at commit) becomes StorageFull, with a message for the user. The open transaction is
    rolled back when the connection is released."""
    try:
        yield
    except Exception as exc:
        if "ORA-12954" in str(exc):
            raise StorageFull(settings.db_storage_limit_gb) from exc
        raise


def _find_existing(cur, file_path: str, source_type: str, owner_user: str | None):
    """Rows for the same file_path + source_type + owner_user."""
    sql = (
        f"SELECT doc_id, file_hash, status FROM {T.DOCUMENTS} "
        "WHERE file_path = :file_path AND source_type = :source_type "
    )
    binds: dict = {"file_path": file_path, "source_type": source_type}
    if owner_user is None:
        sql += "AND owner_user IS NULL"
    else:
        sql += "AND owner_user = :owner_user"
        binds["owner_user"] = owner_user
    cur.execute(sql, binds)
    return cur.fetchall()


def _insert_document(cur, file_path: str, file_name: str, file_type: str, file_hash: str,
                     source_type: str, owner_user: str | None, expires_at: datetime | None,
                     status: str = "PROCESSING", origin: str = "UPLOADS", chat_session_id: int | None = None) -> int:
    doc_id = cur.var(oracledb.DB_TYPE_NUMBER)
    cur.execute(
        f"""
        INSERT INTO {T.DOCUMENTS}
            (file_name, file_path, file_type, file_hash, source_type, owner_user,
             status, uploaded_at, expires_at, origin, chat_session_id)
        VALUES
            (:file_name, :file_path, :file_type, :file_hash, :source_type, :owner_user,
             :status, SYSTIMESTAMP, :expires_at, :origin, :chat_session_id)
        RETURNING doc_id INTO :doc_id
        """,
        {
            "status": status,
            "file_name": file_name,
            "file_path": file_path,
            "file_type": file_type,
            "file_hash": file_hash,
            "source_type": source_type,
            "owner_user": owner_user,
            "expires_at": expires_at,
            "origin": origin,
            "chat_session_id": chat_session_id,
            "doc_id": doc_id,
        },
    )
    return int(doc_id.getvalue()[0])


def _insert_chunks(cur, doc_id: int, chunks, vectors) -> None:
    rows = [
        (doc_id, index, page_number, text, vector)
        for index, ((page_number, text), vector) in enumerate(zip(chunks, vectors))
    ]
    cur.setinputsizes(
        None, None, None, oracledb.DB_TYPE_CLOB, oracledb.DB_TYPE_VECTOR
    )
    sql = (
        f"INSERT INTO {T.CHUNKS} "
        "(doc_id, chunk_index, page_number, chunk_text, embedding, created_at) "
        "VALUES (:1, :2, :3, :4, :5, SYSTIMESTAMP)"
    )
    for start in range(0, len(rows), INSERT_BATCH):
        cur.executemany(sql, rows[start:start + INSERT_BATCH])


class OracleDocumentStore(DocumentStore):
    # ------------------------------------------------------------- ingestion

    def mark_pending(self, file_path, file_name, file_type, file_hash, source_type, owner_user, expires_at,
                     origin="UPLOADS"):
        with _storage_limit(), get_connection() as conn:
            with conn.cursor() as cur:
                existing = _find_existing(cur, file_path, source_type, owner_user)
                if any(h == file_hash and s == "READY" for _, h, s in existing):
                    return
                if existing:
                    for doc_id, _, _ in existing:
                        cur.execute(
                            f"UPDATE {T.DOCUMENTS} SET status = 'PENDING', error_message = NULL, origin = :o, "
                            "chat_session_id = CASE WHEN origin = :o THEN chat_session_id ELSE NULL END "
                            "WHERE doc_id = :id",
                            {"id": doc_id, "o": origin},
                        )
                else:
                    _insert_document(cur, file_path, file_name, file_type, file_hash, source_type,
                                     owner_user, expires_at, status="PENDING", origin=origin)
            conn.commit()

    def begin_ingest(self, file_path, file_name, file_type, file_hash, source_type, owner_user,
                     expires_at, force) -> IngestStart:
        with _storage_limit(), get_connection() as conn:
            with conn.cursor() as cur:
                existing = _find_existing(cur, file_path, source_type, owner_user)
                if not force and any(h == file_hash and s == "READY" for _, h, s in existing):
                    return IngestStart(skipped=True, doc_id=None)
                # New version, or an earlier attempt that failed / never finished:
                # remove the old row; its chunks go with it (ON DELETE CASCADE).
                origin, chat_session_id = "UPLOADS", None      # a new version keeps where the file came from
                for old_id, _, _ in existing:
                    cur.execute(f"SELECT origin, chat_session_id FROM {T.DOCUMENTS} WHERE doc_id = :id", {"id": old_id})
                    found = cur.fetchone()
                    if found:
                        origin, chat_session_id = found[0], found[1]
                    cur.execute(f"DELETE FROM {T.DOCUMENTS} WHERE doc_id = :id", {"id": old_id})
                doc_id = _insert_document(cur, file_path, file_name, file_type, file_hash,
                                          source_type, owner_user, expires_at, origin=origin,
                                          chat_session_id=chat_session_id)
            conn.commit()
        return IngestStart(skipped=False, doc_id=doc_id)

    def finish_ingest(self, doc_id, page_count, chunks, vectors) -> None:
        with _storage_limit(), get_connection() as conn:
            with conn.cursor() as cur:
                _insert_chunks(cur, doc_id, chunks, vectors)
                cur.execute(
                    f"UPDATE {T.DOCUMENTS} SET status = 'READY', page_count = :pages, "
                    "chunk_count = :chunks, indexed_at = SYSTIMESTAMP, error_message = NULL "
                    "WHERE doc_id = :doc_id",
                    {"pages": page_count, "chunks": len(chunks), "doc_id": doc_id},
                )
            conn.commit()

    def mark_failed(self, doc_id, message) -> None:
        with get_connection() as conn:
            with conn.cursor() as cur:
                cur.execute(
                    f"UPDATE {T.DOCUMENTS} SET status = 'FAILED', error_message = :msg "
                    "WHERE doc_id = :doc_id",
                    {"msg": message[:MAX_ERROR_CHARS], "doc_id": doc_id},
                )
            conn.commit()

    def unfinished(self) -> list[dict]:
        with get_connection() as conn:
            with conn.cursor() as cur:
                cur.execute(
                    f"SELECT doc_id, file_path, source_type, owner_user, expires_at FROM {T.DOCUMENTS} "
                    "WHERE source_type IN ('KNOWLEDGE', 'USER_UPLOAD') AND status IN ('PENDING', 'PROCESSING') "
                    "ORDER BY doc_id"
                )
                return [
                    {"doc_id": doc_id, "file_path": file_path, "source_type": source_type,
                     "owner_user": owner_user, "expires_at": expires_at}
                    for doc_id, file_path, source_type, owner_user, expires_at in cur.fetchall()
                ]

    # --------------------------------------------------------------- reading

    def knowledge_exists(self, file_path) -> bool:
        with get_connection() as conn:
            with conn.cursor() as cur:
                cur.execute(
                    f"SELECT COUNT(*) FROM {T.DOCUMENTS} WHERE source_type = 'KNOWLEDGE' AND file_path = :p",
                    {"p": file_path},
                )
                return cur.fetchone()[0] > 0

    def user_upload_exists(self, owner_user, file_path) -> bool:
        with get_connection() as conn:
            with conn.cursor() as cur:
                cur.execute(
                    f"SELECT COUNT(*) FROM {T.DOCUMENTS} WHERE source_type = 'USER_UPLOAD' "
                    "AND owner_user = :u AND file_path = :p", {"u": owner_user, "p": file_path})
                return cur.fetchone()[0] > 0

    def file_path_in_use(self, file_path) -> bool:
        with get_connection() as conn:
            with conn.cursor() as cur:
                cur.execute(f"SELECT COUNT(*) FROM {T.DOCUMENTS} WHERE file_path = :p", {"p": file_path})
                return cur.fetchone()[0] > 0

    def get(self, doc_id) -> dict | None:
        with get_connection() as conn:
            with conn.cursor() as cur:
                cur.execute(
                    f"SELECT file_path, source_type, owner_user FROM {T.DOCUMENTS} WHERE doc_id = :id",
                    {"id": doc_id},
                )
                row = cur.fetchone()
        if row is None:
            return None
        return {"file_path": row[0], "source_type": row[1], "owner_user": row[2]}

    def get_own(self, doc_id, owner_user) -> dict | None:
        with get_connection() as conn:
            with conn.cursor() as cur:
                cur.execute(
                    f"SELECT doc_id, file_name, file_path, origin FROM {T.DOCUMENTS} WHERE doc_id = :id "
                    "AND source_type = 'USER_UPLOAD' AND owner_user = :u",
                    {"id": doc_id, "u": owner_user},
                )
                row = cur.fetchone()
        if row is None:
            return None
        return {"doc_id": row[0], "file_name": row[1], "file_path": row[2], "origin": row[3]}

    def list_visible(self, owner_user, source_type) -> list[dict]:
        sql = (
            f"SELECT {', '.join(LIST_COLUMNS)}, file_path FROM {T.DOCUMENTS} "
            "WHERE (source_type = 'KNOWLEDGE' "
            "OR (source_type = 'USER_UPLOAD' AND owner_user = :me))"
        )
        binds: dict = {"me": owner_user}
        if source_type:
            sql += " AND source_type = :source_type"
            binds["source_type"] = source_type.upper()
        sql += " ORDER BY uploaded_at DESC NULLS LAST, doc_id DESC"
        with get_connection() as conn:
            with conn.cursor() as cur:
                cur.execute(sql, binds)
                documents = []
                for *values, file_path in cur.fetchall():
                    item = dict(zip(LIST_COLUMNS, values))
                    item["file_path"] = file_path
                    documents.append(item)
                return documents

    def valid_ids(self, doc_ids, source_type, owner_user, now) -> set[int]:
        ids = sorted({int(i) for i in doc_ids})
        found: set[int] = set()
        with get_connection() as conn:
            with conn.cursor() as cur:
                for at in range(0, len(ids), 500):
                    part = ids[at:at + 500]
                    names = ", ".join(f":i{n}" for n in range(len(part)))
                    binds = {f"i{n}": v for n, v in enumerate(part)}
                    binds.update(st=source_type, now=now)
                    owner = "d.owner_user IS NULL"
                    if owner_user is not None:
                        owner, binds["o"] = "d.owner_user = :o", owner_user
                    cur.execute(
                        f"SELECT d.doc_id FROM {T.DOCUMENTS} d WHERE d.doc_id IN ({names}) AND d.status = 'READY' "
                        f"AND d.source_type = :st AND {owner} AND (d.expires_at IS NULL OR d.expires_at > :now)", binds)
                    found.update(int(r[0]) for r in cur.fetchall())
        return found

    def names_of(self, doc_ids) -> dict[int, str]:
        ids = sorted({int(i) for i in doc_ids})
        found: dict[int, str] = {}
        with get_connection() as conn:
            with conn.cursor() as cur:
                for at in range(0, len(ids), 500):
                    part = ids[at:at + 500]
                    names = ", ".join(f":i{n}" for n in range(len(part)))
                    cur.execute(f"SELECT doc_id, file_name FROM {T.DOCUMENTS} WHERE doc_id IN ({names})",
                                {f"i{n}": v for n, v in enumerate(part)})
                    found.update({int(i): n for i, n in cur.fetchall()})
        return found

    def list_selectable(self, source_type, owner_user, query, page, page_size, now) -> tuple[list[dict], int]:
        where = ["d.status = 'READY'", "d.source_type = :st", "(d.expires_at IS NULL OR d.expires_at > :now)"]
        binds: dict = {"st": source_type, "now": now}
        if owner_user is None:
            where.append("d.owner_user IS NULL")
        else:
            where.append("d.owner_user = :o")
            binds["o"] = owner_user
        if query and query.strip():
            where.append("LOWER(d.file_name) LIKE :q ESCAPE '\\'")
            text = query.strip().lower().replace("\\", "\\\\").replace("%", "\\%").replace("_", "\\_")
            binds["q"] = f"%{text}%"
        clause = " AND ".join(where)
        columns = ("doc_id", "file_name", "file_type", "page_count", "origin", "expires_at")
        with get_connection() as conn:
            with conn.cursor() as cur:
                cur.execute(f"SELECT COUNT(*) FROM {T.DOCUMENTS} d WHERE {clause}", binds)
                total = int(cur.fetchone()[0])
                cur.execute(
                    f"SELECT {', '.join('d.' + c for c in columns)} FROM {T.DOCUMENTS} d WHERE {clause} "
                    "ORDER BY LOWER(d.file_name), d.doc_id OFFSET :off ROWS FETCH NEXT :n ROWS ONLY",
                    {**binds, "off": (page - 1) * page_size, "n": page_size})
                return [dict(zip(columns, row)) for row in cur.fetchall()], total

    def find_own_by_name(self, owner_user, file_name) -> dict | None:
        columns = ("doc_id", "file_name", "status", "error_message", "page_count", "expires_at")
        with get_connection() as conn:
            with conn.cursor() as cur:
                cur.execute(
                    f"SELECT {', '.join(columns)} FROM {T.DOCUMENTS} WHERE source_type = 'USER_UPLOAD' "
                    "AND owner_user = :u AND file_name = :n ORDER BY doc_id DESC FETCH FIRST 1 ROWS ONLY",
                    {"u": owner_user, "n": file_name})
                row = cur.fetchone()
        return dict(zip(columns, row)) if row else None

    def list_own(self, owner_user) -> list[dict]:
        with get_connection() as conn:
            with conn.cursor() as cur:
                cur.execute(
                    f"SELECT {', '.join(OWN_COLUMNS)} FROM {T.DOCUMENTS} WHERE source_type = 'USER_UPLOAD' "
                    "AND owner_user = :u ORDER BY uploaded_at DESC NULLS LAST, doc_id DESC",
                    {"u": owner_user})
                return [dict(zip(OWN_COLUMNS, row)) for row in cur.fetchall()]

    def list_own_page(self, owner_user, page, page_size) -> tuple[list[dict], int]:
        with get_connection() as conn:
            with conn.cursor() as cur:
                binds = {"u": owner_user}
                cur.execute(
                    f"SELECT COUNT(*) FROM {T.DOCUMENTS} WHERE owner_user = :u AND source_type = 'USER_UPLOAD'",
                    binds)
                total = int(cur.fetchone()[0])
                cur.execute(
                    f"SELECT {', '.join(OWN_COLUMNS)} FROM {T.DOCUMENTS} WHERE owner_user = :u "
                    "AND source_type = 'USER_UPLOAD' ORDER BY uploaded_at DESC NULLS LAST, doc_id DESC "
                    "OFFSET :off ROWS FETCH NEXT :n ROWS ONLY",
                    {**binds, "off": (page - 1) * page_size, "n": page_size})
                return [dict(zip(OWN_COLUMNS, row)) for row in cur.fetchall()], total

    def inspect_by_path(self, file_path) -> tuple[dict | None, int]:
        columns = (
            "doc_id", "file_name", "file_path", "file_type", "file_hash", "source_type",
            "owner_user", "status", "error_message", "page_count", "chunk_count",
            "uploaded_at", "indexed_at", "expires_at",
        )
        with get_connection() as conn:
            with conn.cursor() as cur:
                cur.execute(
                    f"SELECT {', '.join(columns)} FROM {T.DOCUMENTS} "
                    "WHERE file_path = :p AND source_type = 'KNOWLEDGE' "
                    "AND owner_user IS NULL ORDER BY doc_id DESC",
                    {"p": file_path},
                )
                row = cur.fetchone()
                if row is None:
                    return None, 0
                cur.execute(f"SELECT COUNT(*) FROM {T.CHUNKS} WHERE doc_id = :id", {"id": row[0]})
                return dict(zip(columns, row)), cur.fetchone()[0]

    # -------------------------------------------------------------- changing

    def set_pending(self, doc_id) -> None:
        with get_connection() as conn:
            with conn.cursor() as cur:
                cur.execute(
                    f"UPDATE {T.DOCUMENTS} SET status = 'PENDING', error_message = NULL "
                    "WHERE doc_id = :id",
                    {"id": doc_id},
                )
            conn.commit()

    def delete_knowledge(self, doc_id) -> DeletedDocument | None:
        with get_connection() as conn:
            with conn.cursor() as cur:
                cur.execute(
                    f"SELECT file_path, source_type, owner_user FROM {T.DOCUMENTS} WHERE doc_id = :id",
                    {"id": doc_id},
                )
                row = cur.fetchone()
                if row is None or row[1] != "KNOWLEDGE":
                    return None
                file_path, source_type = row[0], row[1]
                cur.execute(f"DELETE FROM {T.DOCUMENTS} WHERE doc_id = :id", {"id": doc_id})
                cur.execute(f"SELECT COUNT(*) FROM {T.DOCUMENTS} WHERE file_path = :p", {"p": file_path})
                still_used = cur.fetchone()[0] > 0
            conn.commit()
        return DeletedDocument(file_path=file_path, source_type=source_type, still_used=still_used)

    def delete_own(self, doc_id, owner_user) -> dict | None:
        with get_connection() as conn:
            with conn.cursor() as cur:
                cur.execute(
                    f"SELECT doc_id, file_name, file_path, origin FROM {T.DOCUMENTS} WHERE doc_id = :id "
                    "AND source_type = 'USER_UPLOAD' AND owner_user = :u",
                    {"id": doc_id, "u": owner_user},
                )
                row = cur.fetchone()
                if row is None:
                    return None
                cur.execute(f"DELETE FROM {T.DOCUMENTS} WHERE doc_id = :id", {"id": doc_id})
            conn.commit()
        return {"file_name": row[1], "file_path": row[2], "origin": row[3]}

    def delete_expired_uploads(self, now) -> list[dict]:
        with get_connection() as conn:
            with conn.cursor() as cur:
                cur.execute(
                    f"SELECT doc_id, file_name, file_path, owner_user, origin FROM {T.DOCUMENTS} "
                    "WHERE source_type = 'USER_UPLOAD' AND expires_at IS NOT NULL AND expires_at <= :now", {"now": now})
                rows = cur.fetchall()
                for row in rows:
                    cur.execute(f"DELETE FROM {T.DOCUMENTS} WHERE doc_id = :id", {"id": row[0]})   # chunks go with it
            conn.commit()
        return [{"doc_id": int(r[0]), "file_name": r[1], "file_path": r[2], "owner_user": r[3], "origin": r[4]}
                for r in rows]

    def set_chat_session(self, owner_user, file_name, session_id) -> None:
        with get_connection() as conn:
            with conn.cursor() as cur:
                cur.execute(
                    f"UPDATE {T.DOCUMENTS} SET chat_session_id = :s WHERE source_type = 'USER_UPLOAD' "
                    "AND owner_user = :u AND file_name = :n AND origin = 'CHAT' AND chat_session_id IS NULL",
                    {"s": session_id, "u": owner_user, "n": file_name})
            conn.commit()

    def chat_files_of(self, owner_user, user_id, session_id, attached_name) -> list[dict]:
        with get_connection() as conn:
            with conn.cursor() as cur:
                cur.execute(
                    f"SELECT d.doc_id, d.file_name, d.file_path FROM {T.DOCUMENTS} d "
                    "WHERE d.source_type = 'USER_UPLOAD' AND d.owner_user = :u AND d.origin = 'CHAT' "
                    "AND (d.chat_session_id = :sid OR d.file_name = :att) "
                    f"AND NOT EXISTS (SELECT 1 FROM {T.CHAT_SESSIONS} s WHERE s.user_id = :usr AND s.is_deleted = 0 "
                    "AND s.session_id <> :sid AND s.attached_file_name = d.file_name) ORDER BY d.doc_id",
                    {"u": owner_user, "usr": user_id, "sid": session_id, "att": attached_name})
                return [{"doc_id": int(r[0]), "file_name": r[1], "file_path": r[2]} for r in cur.fetchall()]
