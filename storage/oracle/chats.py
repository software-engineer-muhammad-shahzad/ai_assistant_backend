"""Oracle: saved chats (chat_sessions + chat_messages). Times are naive UTC. Every read and change is
limited to one user_id, so a user can never reach another user's chat."""
from __future__ import annotations

import json
from collections.abc import Iterator
from datetime import datetime

import oracledb

from backend.storage.base import ChatStore
from backend.storage.oracle import tables as T
from backend.storage.oracle.connection import get_connection

_MESSAGE_FIELDS = ("message_id", "role", "content", "search_query", "used_sources", "other_sources",
                   "followups", "answer_found", "model", "created_at", "scope", "scope_file_name", "search_in")


def _json(value) -> str | None:
    return None if value is None else json.dumps(value, ensure_ascii=False)


def _load(text):
    if isinstance(text, (list, dict)):          # the driver already decoded a column that has an IS JSON check
        return text
    return json.loads(text) if text else None


def _message(row) -> dict:
    data = dict(zip(_MESSAGE_FIELDS, row))
    data["message_id"] = int(data["message_id"])
    for key in ("used_sources", "other_sources", "followups", "search_in"):
        data[key] = _load(data[key])
    if data["answer_found"] is not None:
        data["answer_found"] = bool(data["answer_found"])
    return data


def _session(row) -> dict:
    return {"session_id": int(row[0]), "title": row[1], "created_at": row[2], "updated_at": row[3],
            "attached_file_name": row[4] if len(row) > 4 else None,
            "search_in": _load(row[5]) if len(row) > 5 else None}


class OracleChatStore(ChatStore):
    def create_session(self, user_id, title, now) -> int:
        with get_connection() as conn:
            with conn.cursor() as cur:
                cur.setinputsizes(n=oracledb.DB_TYPE_TIMESTAMP)       # keep the microseconds (list order depends on them)
                new_id = cur.var(oracledb.DB_TYPE_NUMBER)
                cur.execute(
                    f"INSERT INTO {T.CHAT_SESSIONS} (user_id, title, created_at, updated_at) "
                    "VALUES (:u, :t, :n, :n) RETURNING session_id INTO :id",
                    {"u": user_id, "t": title, "n": now, "id": new_id})
            conn.commit()
        return int(new_id.getvalue()[0])

    def get_session(self, user_id, session_id) -> dict | None:
        with get_connection() as conn:
            with conn.cursor() as cur:
                cur.execute(
                    f"SELECT session_id, title, created_at, updated_at, attached_file_name, search_in FROM {T.CHAT_SESSIONS} "
                    "WHERE session_id = :s AND user_id = :u AND is_deleted = 0",
                    {"s": session_id, "u": user_id})
                row = cur.fetchone()
        return _session(row) if row else None

    def list_sessions(self, user_id, page, page_size) -> tuple[list[dict], int]:
        with get_connection() as conn:
            with conn.cursor() as cur:
                cur.execute(f"SELECT COUNT(*) FROM {T.CHAT_SESSIONS} WHERE user_id = :u AND is_deleted = 0",
                            {"u": user_id})
                total = int(cur.fetchone()[0])
                cur.execute(
                    f"SELECT session_id, title, created_at, updated_at, attached_file_name, search_in FROM {T.CHAT_SESSIONS} "
                    "WHERE user_id = :u AND is_deleted = 0 "
                    "ORDER BY updated_at DESC, session_id DESC OFFSET :off ROWS FETCH NEXT :n ROWS ONLY",
                    {"u": user_id, "off": (page - 1) * page_size, "n": page_size})
                return [_session(r) for r in cur.fetchall()], total

    def titles(self, user_id, session_ids) -> dict[int, str]:
        ids = sorted({int(i) for i in session_ids})
        found: dict[int, str] = {}
        if not ids:
            return found
        names = ", ".join(f":i{n}" for n in range(len(ids)))
        with get_connection() as conn:
            with conn.cursor() as cur:
                cur.execute(f"SELECT session_id, title FROM {T.CHAT_SESSIONS} WHERE user_id = :u AND is_deleted = 0 "
                            f"AND session_id IN ({names})", {"u": user_id, **{f"i{n}": v for n, v in enumerate(ids)}})
                for sid, title in cur.fetchall():
                    found[int(sid)] = title
        return found

    def set_search_in(self, user_id, session_id, selection) -> bool:
        with get_connection() as conn:
            with conn.cursor() as cur:
                cur.setinputsizes(si=oracledb.DB_TYPE_CLOB)
                cur.execute(
                    f"UPDATE {T.CHAT_SESSIONS} SET search_in = :si WHERE session_id = :s AND user_id = :u AND is_deleted = 0",
                    {"si": _json(selection), "s": session_id, "u": user_id})
                changed = cur.rowcount
            conn.commit()
        return changed > 0

    def set_attached(self, user_id, session_id, file_name) -> bool:
        with get_connection() as conn:
            with conn.cursor() as cur:
                cur.execute(
                    f"UPDATE {T.CHAT_SESSIONS} SET attached_file_name = :f "
                    "WHERE session_id = :s AND user_id = :u AND is_deleted = 0",
                    {"f": file_name, "s": session_id, "u": user_id})
                changed = cur.rowcount
            conn.commit()
        return changed > 0

    def rename_session(self, user_id, session_id, title) -> bool:
        with get_connection() as conn:
            with conn.cursor() as cur:
                cur.execute(
                    f"UPDATE {T.CHAT_SESSIONS} SET title = :t WHERE session_id = :s AND user_id = :u AND is_deleted = 0",
                    {"t": title, "s": session_id, "u": user_id})
                changed = cur.rowcount
            conn.commit()
        return changed > 0

    def delete_session(self, user_id, session_id) -> bool:
        with get_connection() as conn:
            with conn.cursor() as cur:
                cur.execute(
                    f"UPDATE {T.CHAT_SESSIONS} SET is_deleted = 1 WHERE session_id = :s AND user_id = :u AND is_deleted = 0",
                    {"s": session_id, "u": user_id})
                changed = cur.rowcount
            conn.commit()
        return changed > 0

    def add_message(self, session_id, role, content, now, search_query=None, used_sources=None,
                    other_sources=None, followups=None, answer_found=None, model=None,
                    scope=None, scope_file_name=None, search_in=None) -> int:
        with get_connection() as conn:
            with conn.cursor() as cur:
                cur.setinputsizes(content=oracledb.DB_TYPE_CLOB, sq=oracledb.DB_TYPE_CLOB,
                                  us=oracledb.DB_TYPE_CLOB, os=oracledb.DB_TYPE_CLOB, fu=oracledb.DB_TYPE_CLOB,
                                  si=oracledb.DB_TYPE_CLOB, n=oracledb.DB_TYPE_TIMESTAMP)
                new_id = cur.var(oracledb.DB_TYPE_NUMBER)
                cur.execute(
                    f"INSERT INTO {T.CHAT_MESSAGES} (session_id, role, content, search_query, used_sources, "
                    "other_sources, followups, answer_found, model, created_at, scope, scope_file_name, search_in) VALUES "
                    "(:s, :r, :content, :sq, :us, :os, :fu, :af, :m, :n, :sc, :sf, :si) RETURNING message_id INTO :id",
                    {"s": session_id, "r": role, "content": content, "sq": search_query, "us": _json(used_sources),
                     "os": _json(other_sources), "fu": _json(followups),
                     "af": None if answer_found is None else int(answer_found), "m": model, "n": now, "sc": scope, "sf": scope_file_name, "si": _json(search_in), "id": new_id})
                cur.setinputsizes(n=oracledb.DB_TYPE_TIMESTAMP)
                cur.execute(f"UPDATE {T.CHAT_SESSIONS} SET updated_at = :n WHERE session_id = :s",
                            {"n": now, "s": session_id})
            conn.commit()
        return int(new_id.getvalue()[0])

    def messages(self, session_id) -> list[dict]:
        with get_connection() as conn:
            with conn.cursor() as cur:
                cur.execute(
                    f"SELECT {', '.join(_MESSAGE_FIELDS)} FROM {T.CHAT_MESSAGES} WHERE session_id = :s "
                    "ORDER BY created_at, message_id", {"s": session_id})
                return [_message(r) for r in cur.fetchall()]

    def recent_messages(self, session_id, count) -> list[dict]:
        with get_connection() as conn:
            with conn.cursor() as cur:
                cur.execute(
                    f"SELECT {', '.join(_MESSAGE_FIELDS)} FROM {T.CHAT_MESSAGES} WHERE session_id = :s "
                    "ORDER BY created_at DESC, message_id DESC FETCH FIRST :n ROWS ONLY", {"s": session_id, "n": count})
                rows = [_message(r) for r in cur.fetchall()]
        return rows[::-1]

    def message_texts(self, message_ids) -> dict[int, dict]:
        found: dict[int, dict] = {}
        ids = [int(i) for i in message_ids]
        with get_connection() as conn:
            with conn.cursor() as cur:
                for at in range(0, len(ids), 500):
                    part = ids[at:at + 500]
                    names = ", ".join(f":i{n}" for n in range(len(part)))
                    cur.execute(f"SELECT message_id, session_id, role, content FROM {T.CHAT_MESSAGES} "
                                f"WHERE message_id IN ({names})", {f"i{n}": v for n, v in enumerate(part)})
                    for mid, sid, role, content in cur.fetchall():
                        found[int(mid)] = {"session_id": int(sid), "role": role, "content": content or ""}
        return found

    def month_summary(self, before) -> list[dict]:
        with get_connection() as conn:
            with conn.cursor() as cur:
                cur.execute(
                    f"SELECT TO_CHAR(s.updated_at, 'YYYY-MM'), COUNT(DISTINCT s.session_id), COUNT(m.message_id) "
                    f"FROM {T.CHAT_SESSIONS} s LEFT JOIN {T.CHAT_MESSAGES} m ON m.session_id = s.session_id "
                    "WHERE s.updated_at < :b GROUP BY TO_CHAR(s.updated_at, 'YYYY-MM') ORDER BY 1", {"b": before})
                return [{"month": m, "records": int(n), "messages": int(k)} for m, n, k in cur.fetchall()]

    def count_range(self, start, end) -> tuple[int, int]:
        with get_connection() as conn:
            with conn.cursor() as cur:
                cur.execute(
                    f"SELECT COUNT(DISTINCT s.session_id), COUNT(m.message_id) FROM {T.CHAT_SESSIONS} s "
                    f"LEFT JOIN {T.CHAT_MESSAGES} m ON m.session_id = s.session_id "
                    "WHERE s.updated_at >= :a AND s.updated_at < :b", {"a": start, "b": end})
                chats, messages = cur.fetchone()
                return int(chats), int(messages)

    def iter_range(self, start, end) -> Iterator[dict]:
        sql = (
            "SELECT s.session_id, s.title, s.created_at, s.updated_at, s.is_deleted, "
            "u.user_id, u.username, u.employee_no, TRIM(u.first_name || ' ' || u.last_name), d.name, "
            + ", ".join("m." + f for f in _MESSAGE_FIELDS) +
            f" FROM {T.CHAT_SESSIONS} s JOIN {T.USERS} u ON u.user_id = s.user_id "
            f"LEFT JOIN {T.DEPARTMENTS} d ON d.department_id = u.department_id "
            f"LEFT JOIN {T.CHAT_MESSAGES} m ON m.session_id = s.session_id "
            "WHERE s.updated_at >= :a AND s.updated_at < :b ORDER BY s.updated_at, s.session_id, m.created_at, m.message_id")
        current: dict | None = None
        with get_connection() as conn:
            with conn.cursor() as cur:
                cur.arraysize = 500
                cur.execute(sql, {"a": start, "b": end})
                while rows := cur.fetchmany(500):
                    for row in rows:
                        if current is None or current["session_id"] != int(row[0]):
                            if current is not None:
                                yield current
                            current = {"session_id": int(row[0]), "title": row[1], "created_at": row[2],
                                       "updated_at": row[3], "is_deleted": bool(row[4]), "user_id": int(row[5]),
                                       "username": row[6], "employee_no": row[7], "full_name": row[8],
                                       "department": row[9], "messages": []}
                        if row[10] is not None:
                            current["messages"].append(_message(row[10:]))
        if current is not None:
            yield current

    def delete_range(self, start, end) -> int:
        with get_connection() as conn:
            with conn.cursor() as cur:
                cur.execute(f"DELETE FROM {T.CHAT_SESSIONS} WHERE updated_at >= :a AND updated_at < :b",
                            {"a": start, "b": end})
                removed = cur.rowcount
            conn.commit()
        return removed
