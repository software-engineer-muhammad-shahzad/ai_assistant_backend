"""PostgreSQL: the documents table and its chunks (saving, listing, deleting).

All times are naive UTC datetimes (see connection.py). Deleting a document deletes its chunks (ON DELETE CASCADE).
"""
from __future__ import annotations

from contextlib import contextmanager
from datetime import datetime

import psycopg
from pgvector import Vector

from backend.storage.base import (FILE_KINDS, LIST_COLUMNS, OWN_COLUMNS, DeletedDocument, DocumentStore, IngestStart)
from backend.storage.errors import StorageFull
from backend.storage.postgres.connection import transaction

INSERT_BATCH = 200          # chunks per executemany call
MAX_ERROR_CHARS = 1000      # what is stored in documents.error_message


def _name_pattern(text: str) -> str:
    """A LIKE pattern for "the name contains this text": % and _ typed by a person are ordinary characters."""
    text = text.strip().lower().replace("\\", "\\\\").replace("%", "\\%").replace("_", "\\_")
    return f"%{text}%"


def _of_kind(source_type: str, owner_user: str | None) -> tuple[str, dict]:
    if owner_user is None:
        return "source_type = %(st)s", {"st": source_type}
    return "source_type = %(st)s AND owner_user = %(o)s", {"st": source_type, "o": owner_user}


def vector_of(values) -> Vector:
    """An embedding (array('f') or a list of floats) as a pgvector value."""
    return Vector([float(x) for x in values])


@contextmanager
def _storage_limit():
    """A write that PostgreSQL refuses because the disk is full (SQLSTATE 53100) becomes StorageFull, with a message
    for the user. The open transaction is rolled back by transaction()."""
    try:
        yield
    except psycopg.errors.DiskFull as exc:
        raise StorageFull() from exc


def _clean(value):
    """Text without NUL characters (PostgreSQL refuses them; a damaged PDF can contain them). Other values unchanged."""
    return value.replace("\x00", "") if isinstance(value, str) else value


def _find_existing(cur, file_path: str, source_type: str, owner_user: str | None):
    """Rows for the same file_path + source_type + owner_user: (doc_id, file_hash, status)."""
    sql = "SELECT doc_id, file_hash, status FROM documents WHERE file_path = %(p)s AND source_type = %(s)s AND "
    sql += "owner_user IS NULL" if owner_user is None else "owner_user = %(o)s"
    return cur.execute(sql, {"p": file_path, "s": source_type, "o": owner_user}).fetchall()


def _insert_document(cur, file_path: str, file_name: str, file_type: str, file_hash: str, source_type: str,
                     owner_user: str | None, expires_at: datetime | None, status: str = "PROCESSING",
                     origin: str = "UPLOADS", chat_session_id: int | None = None) -> int:
    return int(cur.execute(
        "INSERT INTO documents (file_name, file_path, file_type, file_hash, source_type, owner_user, status, "
        "uploaded_at, expires_at, origin, chat_session_id) VALUES (%(file_name)s, %(file_path)s, %(file_type)s, "
        "%(file_hash)s, %(source_type)s, %(owner_user)s, %(status)s, now(), %(expires_at)s, %(origin)s, %(chat_session_id)s) "
        "RETURNING doc_id",
        {"file_name": file_name, "file_path": file_path, "file_type": file_type, "file_hash": file_hash,
         "source_type": source_type, "owner_user": owner_user, "status": status, "expires_at": expires_at,
         "origin": origin, "chat_session_id": chat_session_id}).fetchone()[0])


def _insert_chunks(cur, doc_id: int, chunks, vectors) -> None:
    rows = [(doc_id, index, page_number, _clean(text), vector_of(vector))
            for index, ((page_number, text), vector) in enumerate(zip(chunks, vectors))]
    sql = ("INSERT INTO document_chunks (doc_id, chunk_index, page_number, chunk_text, embedding) "
           "VALUES (%s, %s, %s, %s, %s)")
    for start in range(0, len(rows), INSERT_BATCH):
        cur.executemany(sql, rows[start:start + INSERT_BATCH])


class PostgresDocumentStore(DocumentStore):
    # ------------------------------------------------------------- ingestion

    def mark_pending(self, file_path, file_name, file_type, file_hash, source_type, owner_user, expires_at,
                     origin="UPLOADS"):
        file_path, file_name, file_type, file_hash, owner_user = map(
            _clean, (file_path, file_name, file_type, file_hash, owner_user))
        with _storage_limit(), transaction() as conn:
            cur = conn.cursor()
            existing = _find_existing(cur, file_path, source_type, owner_user)
            if any(h == file_hash and s == "READY" for _, h, s in existing):
                return
            if existing:
                for doc_id, _, _ in existing:
                    cur.execute(
                        "UPDATE documents SET status = 'PENDING', error_message = NULL, origin = %(o)s::varchar, "
                        "chat_session_id = CASE WHEN origin = %(o)s::varchar THEN chat_session_id ELSE NULL END "
                        "WHERE doc_id = %(id)s", {"id": doc_id, "o": origin})
            else:
                _insert_document(cur, file_path, file_name, file_type, file_hash, source_type, owner_user,
                                 expires_at, status="PENDING", origin=origin)

    def begin_ingest(self, file_path, file_name, file_type, file_hash, source_type, owner_user,
                     expires_at, force) -> IngestStart:
        file_path, file_name, file_type, file_hash, owner_user = map(
            _clean, (file_path, file_name, file_type, file_hash, owner_user))
        with _storage_limit(), transaction() as conn:
            cur = conn.cursor()
            existing = _find_existing(cur, file_path, source_type, owner_user)
            if not force and any(h == file_hash and s == "READY" for _, h, s in existing):
                return IngestStart(skipped=True, doc_id=None)
            # New version, or an earlier attempt that failed / never finished: remove the old row (its chunks go
            # with it) and keep where the file came from.
            origin, chat_session_id = "UPLOADS", None
            for old_id, _, _ in existing:
                found = cur.execute("SELECT origin, chat_session_id FROM documents WHERE doc_id = %s", (old_id,)).fetchone()
                if found:
                    origin, chat_session_id = found
                cur.execute("DELETE FROM documents WHERE doc_id = %s", (old_id,))
            doc_id = _insert_document(cur, file_path, file_name, file_type, file_hash, source_type, owner_user,
                                      expires_at, origin=origin, chat_session_id=chat_session_id)
        return IngestStart(skipped=False, doc_id=doc_id)

    def finish_ingest(self, doc_id, page_count, chunks, vectors) -> None:
        with _storage_limit(), transaction() as conn:                     # all chunks and READY in ONE commit
            cur = conn.cursor()
            _insert_chunks(cur, doc_id, chunks, vectors)
            cur.execute(
                "UPDATE documents SET status = 'READY', page_count = %(pages)s, chunk_count = %(chunks)s, "
                "indexed_at = now(), error_message = NULL WHERE doc_id = %(id)s",
                {"pages": page_count, "chunks": len(chunks), "id": doc_id})

    def mark_failed(self, doc_id, message) -> None:
        with transaction() as conn:
            conn.execute("UPDATE documents SET status = 'FAILED', error_message = %s WHERE doc_id = %s",
                         (_clean(message)[:MAX_ERROR_CHARS], doc_id))

    def unfinished(self) -> list[dict]:
        with transaction() as conn:
            rows = conn.execute(
                "SELECT doc_id, file_path, source_type, owner_user, expires_at FROM documents "
                "WHERE source_type IN ('KNOWLEDGE', 'USER_UPLOAD') AND status IN ('PENDING', 'PROCESSING') "
                "ORDER BY doc_id").fetchall()
        return [{"doc_id": r[0], "file_path": r[1], "source_type": r[2], "owner_user": r[3], "expires_at": r[4]}
                for r in rows]

    # --------------------------------------------------------------- reading

    def _count(self, sql: str, params) -> int:
        with transaction() as conn:
            return int(conn.execute(sql, params).fetchone()[0])

    def knowledge_exists(self, file_path) -> bool:
        return self._count("SELECT COUNT(*) FROM documents WHERE source_type = 'KNOWLEDGE' AND file_path = %s", (file_path,)) > 0

    def user_upload_exists(self, owner_user, file_path) -> bool:
        return self._count("SELECT COUNT(*) FROM documents WHERE source_type = 'USER_UPLOAD' AND owner_user = %s "
                           "AND file_path = %s", (owner_user, file_path)) > 0

    def file_path_in_use(self, file_path) -> bool:
        return self._count("SELECT COUNT(*) FROM documents WHERE file_path = %s", (file_path,)) > 0

    def get(self, doc_id) -> dict | None:
        with transaction() as conn:
            row = conn.execute("SELECT file_path, source_type, owner_user FROM documents WHERE doc_id = %s", (doc_id,)).fetchone()
        return None if row is None else {"file_path": row[0], "source_type": row[1], "owner_user": row[2]}

    def get_own(self, doc_id, owner_user) -> dict | None:
        with transaction() as conn:
            row = conn.execute(
                "SELECT doc_id, file_name, file_path, origin FROM documents WHERE doc_id = %s "
                "AND source_type = 'USER_UPLOAD' AND owner_user = %s", (doc_id, owner_user)).fetchone()
        return None if row is None else {"doc_id": row[0], "file_name": row[1], "file_path": row[2], "origin": row[3]}

    def list_visible_page(self, owner_user, source_type, query, status, kind, page, page_size) -> tuple[list[dict], int]:
        source_type = source_type.upper() if source_type else None
        params: dict = {"me": owner_user}
        if source_type == "KNOWLEDGE":
            where = ["source_type = 'KNOWLEDGE'"]
        else:
            where = ["(source_type = 'KNOWLEDGE' OR (source_type = 'USER_UPLOAD' AND owner_user = %(me)s))"]
            if source_type:
                where.append("source_type = %(st)s")
                params["st"] = source_type
        if query and query.strip():
            where.append("LOWER(file_name) LIKE %(q)s ESCAPE '\\'")
            params["q"] = _name_pattern(query)
        if status:
            where.append("status = %(status)s")
            params["status"] = status.upper()
        if kind == "image":
            where.append("LOWER(COALESCE(file_type, '')) <> ALL(%(kinds)s::text[])")
            params["kinds"] = list(FILE_KINDS)
        elif kind:
            where.append("LOWER(file_type) = %(kind)s")
            params["kind"] = kind.lower()
        clause = " AND ".join(where)
        with transaction() as conn:
            total = int(conn.execute(f"SELECT COUNT(*) FROM documents WHERE {clause}", params).fetchone()[0])
            rows = conn.execute(
                f"SELECT {', '.join(LIST_COLUMNS)}, file_path FROM documents WHERE {clause} "
                "ORDER BY uploaded_at DESC, doc_id DESC OFFSET %(off)s ROWS FETCH NEXT %(n)s ROWS ONLY",
                {**params, "off": (page - 1) * page_size, "n": page_size}).fetchall()
        documents = []
        for *values, file_path in rows:
            item = dict(zip(LIST_COLUMNS, values))
            item["file_path"] = file_path
            documents.append(item)
        return documents, total

    def counts_by_status(self, source_type, owner_user, active_limit) -> dict:
        where, params = _of_kind(source_type, owner_user)
        with transaction() as conn:
            total, chunks, failed, active = conn.execute(
                "SELECT COUNT(*), COALESCE(SUM(chunk_count), 0), COUNT(*) FILTER (WHERE status = 'FAILED'), "
                f"COUNT(*) FILTER (WHERE status IN ('PENDING', 'PROCESSING')) FROM documents WHERE {where}",
                params).fetchone()
            names = conn.execute(
                f"SELECT file_name FROM documents WHERE {where} AND status IN ('PENDING', 'PROCESSING') "
                "ORDER BY doc_id LIMIT %(n)s", {**params, "n": active_limit}).fetchall() if active else []
        return {"total": int(total), "chunks": int(chunks), "failed": int(failed), "active": int(active),
                "active_names": [r[0] for r in names]}

    def statuses_by_name(self, source_type, owner_user, names) -> dict[str, dict]:
        if not names:
            return {}
        where, params = _of_kind(source_type, owner_user)
        with transaction() as conn:
            rows = conn.execute(
                "SELECT DISTINCT ON (file_name) file_name, status, error_message FROM documents "
                f"WHERE {where} AND file_name = ANY(%(names)s::text[]) ORDER BY file_name, doc_id DESC",
                {**params, "names": list(names)}).fetchall()
        return {name: {"status": status, "error_message": error} for name, status, error in rows}

    def valid_ids(self, doc_ids, source_type, owner_user, now) -> set[int]:
        ids = sorted({int(i) for i in doc_ids})
        if not ids:
            return set()
        owner = "d.owner_user IS NULL" if owner_user is None else "d.owner_user = %(o)s"
        with transaction() as conn:
            rows = conn.execute(
                "SELECT d.doc_id FROM documents d WHERE d.doc_id = ANY(%(ids)s::bigint[]) AND d.status = 'READY' "
                f"AND d.source_type = %(st)s AND {owner} AND (d.expires_at IS NULL OR d.expires_at > %(now)s)",
                {"ids": ids, "st": source_type, "o": owner_user, "now": now}).fetchall()
        return {int(r[0]) for r in rows}

    def names_of(self, doc_ids) -> dict[int, str]:
        ids = sorted({int(i) for i in doc_ids})
        if not ids:
            return {}
        with transaction() as conn:
            rows = conn.execute("SELECT doc_id, file_name FROM documents WHERE doc_id = ANY(%s::bigint[])", (ids,)).fetchall()
        return {int(i): n for i, n in rows}

    def list_selectable(self, source_type, owner_user, query, page, page_size, now) -> tuple[list[dict], int]:
        where = ["d.status = 'READY'", "d.source_type = %(st)s", "(d.expires_at IS NULL OR d.expires_at > %(now)s)"]
        params: dict = {"st": source_type, "now": now}
        if owner_user is None:
            where.append("d.owner_user IS NULL")
        else:
            where.append("d.owner_user = %(o)s")
            params["o"] = owner_user
        if query and query.strip():
            where.append("LOWER(d.file_name) LIKE %(q)s ESCAPE '\\'")
            params["q"] = _name_pattern(query)
        clause = " AND ".join(where)
        columns = ("doc_id", "file_name", "file_type", "page_count", "origin", "expires_at")
        with transaction() as conn:
            total = int(conn.execute(f"SELECT COUNT(*) FROM documents d WHERE {clause}", params).fetchone()[0])
            rows = conn.execute(
                f"SELECT {', '.join('d.' + c for c in columns)} FROM documents d WHERE {clause} "
                "ORDER BY LOWER(d.file_name), d.doc_id OFFSET %(off)s ROWS FETCH NEXT %(n)s ROWS ONLY",
                {**params, "off": (page - 1) * page_size, "n": page_size}).fetchall()
        return [dict(zip(columns, row)) for row in rows], total

    def find_own_by_name(self, owner_user, file_name) -> dict | None:
        columns = ("doc_id", "file_name", "status", "error_message", "page_count", "expires_at")
        with transaction() as conn:
            row = conn.execute(
                f"SELECT {', '.join(columns)} FROM documents WHERE source_type = 'USER_UPLOAD' AND owner_user = %s "
                "AND file_name = %s ORDER BY doc_id DESC LIMIT 1", (owner_user, file_name)).fetchone()
        return dict(zip(columns, row)) if row else None

    def list_own_page(self, owner_user, page, page_size) -> tuple[list[dict], int]:
        with transaction() as conn:
            total = int(conn.execute("SELECT COUNT(*) FROM documents WHERE owner_user = %s AND source_type = 'USER_UPLOAD'",
                                     (owner_user,)).fetchone()[0])
            rows = conn.execute(
                f"SELECT {', '.join(OWN_COLUMNS)} FROM documents WHERE owner_user = %(u)s AND source_type = 'USER_UPLOAD' "
                "ORDER BY uploaded_at DESC, doc_id DESC OFFSET %(off)s ROWS FETCH NEXT %(n)s ROWS ONLY",
                {"u": owner_user, "off": (page - 1) * page_size, "n": page_size}).fetchall()
        return [dict(zip(OWN_COLUMNS, row)) for row in rows], total

    def inspect_by_path(self, file_path) -> tuple[dict | None, int]:
        columns = ("doc_id", "file_name", "file_path", "file_type", "file_hash", "source_type", "owner_user", "status",
                   "error_message", "page_count", "chunk_count", "uploaded_at", "indexed_at", "expires_at")
        with transaction() as conn:
            row = conn.execute(
                f"SELECT {', '.join(columns)} FROM documents WHERE file_path = %s AND source_type = 'KNOWLEDGE' "
                "AND owner_user IS NULL ORDER BY doc_id DESC LIMIT 1", (file_path,)).fetchone()
            if row is None:
                return None, 0
            count = int(conn.execute("SELECT COUNT(*) FROM document_chunks WHERE doc_id = %s", (row[0],)).fetchone()[0])
        return dict(zip(columns, row)), count

    # -------------------------------------------------------------- changing

    def set_pending(self, doc_id) -> None:
        with transaction() as conn:
            conn.execute("UPDATE documents SET status = 'PENDING', error_message = NULL WHERE doc_id = %s", (doc_id,))

    def delete_knowledge(self, doc_id) -> DeletedDocument | None:
        with transaction() as conn:
            row = conn.execute("SELECT file_path, source_type FROM documents WHERE doc_id = %s", (doc_id,)).fetchone()
            if row is None or row[1] != "KNOWLEDGE":
                return None
            conn.execute("DELETE FROM documents WHERE doc_id = %s", (doc_id,))
            still_used = int(conn.execute("SELECT COUNT(*) FROM documents WHERE file_path = %s", (row[0],)).fetchone()[0]) > 0
        return DeletedDocument(file_path=row[0], source_type=row[1], still_used=still_used)

    def delete_own(self, doc_id, owner_user) -> dict | None:
        with transaction() as conn:
            row = conn.execute(
                "DELETE FROM documents WHERE doc_id = %s AND source_type = 'USER_UPLOAD' AND owner_user = %s "
                "RETURNING file_name, file_path, origin", (doc_id, owner_user)).fetchone()
        return None if row is None else {"file_name": row[0], "file_path": row[1], "origin": row[2]}

    def delete_expired_uploads(self, now) -> list[dict]:
        with transaction() as conn:                 # rows, chunks (cascade) and vectors go in one statement
            rows = conn.execute(
                "DELETE FROM documents WHERE source_type = 'USER_UPLOAD' AND expires_at IS NOT NULL AND expires_at <= %s "
                "RETURNING doc_id, file_name, file_path, owner_user, origin", (now,)).fetchall()
        return [{"doc_id": int(r[0]), "file_name": r[1], "file_path": r[2], "owner_user": r[3], "origin": r[4]} for r in rows]

    def set_chat_session(self, owner_user, file_name, session_id) -> None:
        with transaction() as conn:
            conn.execute(
                "UPDATE documents SET chat_session_id = %s WHERE source_type = 'USER_UPLOAD' AND owner_user = %s "
                "AND file_name = %s AND origin = 'CHAT' AND chat_session_id IS NULL", (session_id, owner_user, file_name))

    def chat_files_of(self, owner_user, user_id, session_id, attached_name) -> list[dict]:
        with transaction() as conn:
            rows = conn.execute(
                "SELECT d.doc_id, d.file_name, d.file_path FROM documents d WHERE d.source_type = 'USER_UPLOAD' "
                "AND d.owner_user = %(u)s AND d.origin = 'CHAT' AND (d.chat_session_id = %(sid)s OR d.file_name = %(att)s) "
                "AND NOT EXISTS (SELECT 1 FROM chat_sessions s WHERE s.user_id = %(usr)s AND s.is_deleted = false "
                "AND s.session_id <> %(sid)s AND s.attached_file_name = d.file_name) ORDER BY d.doc_id",
                {"u": owner_user, "usr": user_id, "sid": session_id, "att": attached_name}).fetchall()
        return [{"doc_id": int(r[0]), "file_name": r[1], "file_path": r[2]} for r in rows]
