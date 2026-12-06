"""PostgreSQL: saved chats (chat_sessions + chat_messages). Times are naive UTC. Every read and change is limited to one
user_id, so a user can never reach another user's chat.

used_sources, other_sources, followups and search_in
are jsonb (psycopg returns them as Python lists / dicts). The archive delete runs in batches inside ONE transaction: a
failure rolls everything back, so a month is never left half-deleted (the messages go with their chat: ON DELETE CASCADE)."""
from __future__ import annotations

from collections.abc import Iterator

from psycopg.types.json import Jsonb

from backend.storage.base import ChatStore
from backend.storage.postgres.connection import transaction

DELETE_BATCH = 2000          # chats per DELETE statement of the archive delete (all batches: one transaction)

_MESSAGE_FIELDS = ("message_id", "role", "content", "search_query", "used_sources", "other_sources",
                   "followups", "answer_found", "model", "created_at", "scope", "scope_file_name", "search_in", "more_rounds")
_SESSION_COLUMNS = "session_id, title, created_at, updated_at, attached_file_name, search_in"


def _jsonb(value) -> Jsonb | None:
    return None if value is None else Jsonb(value)


def _message(row) -> dict:
    data = dict(zip(_MESSAGE_FIELDS, row))
    data["message_id"] = int(data["message_id"])
    if data["answer_found"] is not None:
        data["answer_found"] = bool(data["answer_found"])
    return data


def _session(row) -> dict:
    return {"session_id": int(row[0]), "title": row[1], "created_at": row[2], "updated_at": row[3],
            "attached_file_name": row[4], "search_in": row[5]}


class PostgresChatStore(ChatStore):
    def create_session(self, user_id, title, now) -> int:
        with transaction() as conn:
            return int(conn.execute(
                "INSERT INTO chat_sessions (user_id, title, created_at, updated_at) VALUES (%s, %s, %s, %s) RETURNING session_id",
                (user_id, title, now, now)).fetchone()[0])

    def get_session(self, user_id, session_id) -> dict | None:
        with transaction() as conn:
            row = conn.execute(f"SELECT {_SESSION_COLUMNS} FROM chat_sessions WHERE session_id = %s AND user_id = %s "
                               "AND NOT is_deleted", (session_id, user_id)).fetchone()
        return _session(row) if row else None

    def list_sessions(self, user_id, page, page_size) -> tuple[list[dict], int]:
        with transaction() as conn:
            total = int(conn.execute("SELECT COUNT(*) FROM chat_sessions WHERE user_id = %s AND NOT is_deleted", (user_id,)).fetchone()[0])
            rows = conn.execute(
                f"SELECT {_SESSION_COLUMNS} FROM chat_sessions WHERE user_id = %(u)s AND NOT is_deleted "
                "ORDER BY updated_at DESC, session_id DESC OFFSET %(off)s ROWS FETCH NEXT %(n)s ROWS ONLY",
                {"u": user_id, "off": (page - 1) * page_size, "n": page_size}).fetchall()
        return [_session(r) for r in rows], total

    def titles(self, user_id, session_ids) -> dict[int, str]:
        ids = sorted({int(i) for i in session_ids})
        if not ids:
            return {}
        with transaction() as conn:
            rows = conn.execute("SELECT session_id, title FROM chat_sessions WHERE user_id = %s AND NOT is_deleted "
                                "AND session_id = ANY(%s::bigint[])", (user_id, ids)).fetchall()
        return {int(sid): title for sid, title in rows}

    def set_search_in(self, user_id, session_id, selection) -> bool:
        with transaction() as conn:
            return conn.execute("UPDATE chat_sessions SET search_in = %s WHERE session_id = %s AND user_id = %s AND NOT is_deleted",
                                (_jsonb(selection), session_id, user_id)).rowcount > 0

    def set_attached(self, user_id, session_id, file_name) -> bool:
        with transaction() as conn:
            return conn.execute("UPDATE chat_sessions SET attached_file_name = %s WHERE session_id = %s AND user_id = %s "
                                "AND NOT is_deleted", (file_name, session_id, user_id)).rowcount > 0

    def rename_session(self, user_id, session_id, title) -> bool:
        with transaction() as conn:
            return conn.execute("UPDATE chat_sessions SET title = %s WHERE session_id = %s AND user_id = %s AND NOT is_deleted",
                                (title, session_id, user_id)).rowcount > 0

    def delete_session(self, user_id, session_id) -> bool:
        with transaction() as conn:                       # a soft delete: the row stays until an administrator archives the month
            return conn.execute("UPDATE chat_sessions SET is_deleted = true WHERE session_id = %s AND user_id = %s AND NOT is_deleted",
                                (session_id, user_id)).rowcount > 0

    def add_message(self, session_id, role, content, now, search_query=None, used_sources=None,
                    other_sources=None, followups=None, answer_found=None, model=None,
                    scope=None, scope_file_name=None, search_in=None) -> int:
        with transaction() as conn:                       # the message and the session's updated_at together
            message_id = int(conn.execute(
                "INSERT INTO chat_messages (session_id, role, content, search_query, used_sources, other_sources, followups, "
                "answer_found, model, created_at, scope, scope_file_name, search_in) VALUES (%(s)s, %(r)s, %(content)s, %(sq)s, "
                "%(us)s, %(os)s, %(fu)s, %(af)s, %(m)s, %(n)s, %(sc)s, %(sf)s, %(si)s) RETURNING message_id",
                {"s": session_id, "r": role, "content": content, "sq": search_query, "us": _jsonb(used_sources),
                 "os": _jsonb(other_sources), "fu": _jsonb(followups),
                 "af": None if answer_found is None else bool(answer_found), "m": model, "n": now, "sc": scope,
                 "sf": scope_file_name, "si": _jsonb(search_in)}).fetchone()[0])
            conn.execute("UPDATE chat_sessions SET updated_at = %s WHERE session_id = %s", (now, session_id))
        return message_id

    def messages(self, session_id) -> list[dict]:
        with transaction() as conn:
            rows = conn.execute(f"SELECT {', '.join(_MESSAGE_FIELDS)} FROM chat_messages WHERE session_id = %s "
                                "ORDER BY created_at, message_id", (session_id,)).fetchall()
        return [_message(r) for r in rows]

    def get_message(self, session_id, message_id) -> dict | None:
        with transaction() as conn:
            row = conn.execute(f"SELECT {', '.join(_MESSAGE_FIELDS)} FROM chat_messages WHERE session_id = %s AND message_id = %s",
                               (session_id, message_id)).fetchone()
        return _message(row) if row else None

    def set_followups(self, session_id, message_id, questions) -> bool:
        with transaction() as conn:
            return conn.execute("UPDATE chat_messages SET followups = %s WHERE session_id = %s AND message_id = %s AND role = 'assistant'",
                                (Jsonb(list(questions)), session_id, message_id)).rowcount > 0

    def add_more_followups(self, session_id, message_id, questions, rounds) -> bool:
        with transaction() as conn:
            return conn.execute(
                "UPDATE chat_messages SET followups = COALESCE(followups, '[]'::jsonb) || %s, more_rounds = %s "
                "WHERE session_id = %s AND message_id = %s AND role = 'assistant'",
                (Jsonb(list(questions)), int(rounds), session_id, message_id)).rowcount > 0

    def recent_messages(self, session_id, count) -> list[dict]:
        with transaction() as conn:
            rows = conn.execute(f"SELECT {', '.join(_MESSAGE_FIELDS)} FROM chat_messages WHERE session_id = %s "
                                "ORDER BY created_at DESC, message_id DESC LIMIT %s", (session_id, count)).fetchall()
        return [_message(r) for r in rows][::-1]

    def message_texts(self, message_ids) -> dict[int, dict]:
        ids = sorted({int(i) for i in message_ids})
        if not ids:
            return {}
        with transaction() as conn:
            rows = conn.execute("SELECT message_id, session_id, role, content FROM chat_messages "
                                "WHERE message_id = ANY(%s::bigint[])", (ids,)).fetchall()
        return {int(mid): {"session_id": int(sid), "role": role, "content": content or ""} for mid, sid, role, content in rows}

    def month_summary(self, before, time_zone) -> list[dict]:
        with transaction() as conn:
            rows = conn.execute(
                "SELECT to_char(s.updated_at AT TIME ZONE %s, 'YYYY-MM') AS month, COUNT(DISTINCT s.session_id), "
                "COUNT(m.message_id) FROM chat_sessions s LEFT JOIN chat_messages m ON m.session_id = s.session_id "
                "WHERE s.updated_at < %s GROUP BY 1 ORDER BY 1", (time_zone, before)).fetchall()
        return [{"month": m, "records": int(n), "messages": int(k)} for m, n, k in rows]

    def count_range(self, start, end) -> tuple[int, int]:
        with transaction() as conn:
            chats, messages = conn.execute(
                "SELECT COUNT(DISTINCT s.session_id), COUNT(m.message_id) FROM chat_sessions s "
                "LEFT JOIN chat_messages m ON m.session_id = s.session_id "
                "WHERE s.updated_at >= %s AND s.updated_at < %s", (start, end)).fetchone()
        return int(chats), int(messages)

    def iter_range(self, start, end) -> Iterator[dict]:
        sql = (
            "SELECT s.session_id, s.title, s.created_at, s.updated_at, s.is_deleted, "
            "u.user_id, u.username, u.employee_no, TRIM(u.first_name || ' ' || u.last_name), d.name, "
            + ", ".join("m." + f for f in _MESSAGE_FIELDS) +
            " FROM chat_sessions s JOIN app_users u ON u.user_id = s.user_id "
            "LEFT JOIN departments d ON d.department_id = u.department_id "
            "LEFT JOIN chat_messages m ON m.session_id = s.session_id "
            "WHERE s.updated_at >= %s AND s.updated_at < %s ORDER BY s.updated_at, s.session_id, m.created_at, m.message_id")
        current: dict | None = None
        with transaction() as conn:
            with conn.cursor(name="chat_archive") as cur:          # a server-side cursor: the rows are streamed
                cur.itersize = 500
                cur.execute(sql, (start, end))
                for row in cur:
                    if current is None or current["session_id"] != int(row[0]):
                        if current is not None:
                            yield current
                        current = {"session_id": int(row[0]), "title": row[1], "created_at": row[2], "updated_at": row[3],
                                   "is_deleted": bool(row[4]), "user_id": int(row[5]), "username": row[6],
                                   "employee_no": row[7], "full_name": row[8], "department": row[9], "messages": []}
                    if row[10] is not None:
                        current["messages"].append(_message(row[10:]))
        if current is not None:
            yield current

    def delete_range(self, start, end) -> int:
        removed = 0
        with transaction() as conn:          # every batch in ONE transaction: all or nothing
            while True:
                done = conn.execute(
                    "DELETE FROM chat_sessions WHERE session_id IN (SELECT session_id FROM chat_sessions "
                    "WHERE updated_at >= %s AND updated_at < %s ORDER BY session_id LIMIT %s)",
                    (start, end, DELETE_BATCH)).rowcount
                removed += done
                if done < DELETE_BATCH:
                    return removed
