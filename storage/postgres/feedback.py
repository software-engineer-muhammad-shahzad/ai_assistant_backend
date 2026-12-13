"""PostgreSQL: answer feedback (table answer_feedback, sql/postgres/14_feedback.sql). Times are naive UTC.

A row carries its own snapshot of the question and the answer, so nothing here joins the chat tables except to take
that snapshot."""
from __future__ import annotations

from psycopg.types.json import Jsonb

from backend.storage.base import FeedbackStore
from backend.storage.postgres.connection import transaction

_FIELDS = ("feedback_id", "message_id", "session_id", "user_id", "employee_no", "full_name", "department_id", "department",
           "rating", "reasons", "comment", "question", "answer", "search_query", "sources", "model", "answer_language",
           "answer_found", "number_check", "status", "admin_note", "reviewed_by", "reviewed_at", "exported_at",
           "created_at", "updated_at")
_SELECT = f"SELECT {', '.join(_FIELDS)} FROM answer_feedback"


def _row(row) -> dict:
    return dict(zip(_FIELDS, row))


def _where(rating=None, reason=None, document=None, department_id=None, status=None, date_from=None, date_to=None):
    where, params = ["true"], {}
    for column, value in (("rating", rating), ("department_id", department_id), ("status", status)):
        if value is not None:
            where.append(f"{column} = %({column})s")
            params[column] = value
    if reason:
        where.append("reasons ? %(reason)s")
        params["reason"] = reason
    if document:
        where.append("EXISTS (SELECT 1 FROM jsonb_array_elements(sources) s WHERE s->>'file_name' = %(document)s)")
        params["document"] = document
    if date_from:
        where.append("created_at >= %(dfrom)s")
        params["dfrom"] = date_from
    if date_to:
        where.append("created_at < %(dto)s")
        params["dto"] = date_to
    return " AND ".join(where), params


class PostgresFeedbackStore(FeedbackStore):
    def answer_of(self, user_id, session_id, message_id) -> dict | None:
        with transaction() as conn:
            row = conn.execute(
                "SELECT m.content, m.search_query, m.used_sources, m.model, m.answer_found, "
                "to_jsonb(m)->'number_check' "                          # works with or without sql 13
                "FROM chat_messages m JOIN chat_sessions s ON s.session_id = m.session_id "
                "WHERE m.message_id = %s AND m.session_id = %s AND s.user_id = %s AND NOT s.is_deleted AND m.role = 'assistant'",
                (message_id, session_id, user_id)).fetchone()
            if row is None:
                return None
            asked = conn.execute(
                "SELECT content, search_query FROM chat_messages WHERE session_id = %s AND role = 'user' AND message_id < %s "
                "ORDER BY message_id DESC LIMIT 1", (session_id, message_id)).fetchone()
        question, english = asked if asked else ("", None)
        return {"answer": row[0] or "", "search_query": row[1] or english or question, "sources": row[2] or [],
                "model": row[3], "answer_found": row[4], "number_check": row[5], "question": question or ""}

    def get(self, message_id, user_id) -> dict | None:
        with transaction() as conn:
            row = conn.execute(f"{_SELECT} WHERE message_id = %s AND user_id = %s", (message_id, user_id)).fetchone()
        return _row(row) if row else None

    def get_by_id(self, feedback_id) -> dict | None:
        with transaction() as conn:
            row = conn.execute(f"{_SELECT} WHERE feedback_id = %s", (feedback_id,)).fetchone()
        return _row(row) if row else None

    def of_session(self, session_id, user_id) -> list[dict]:
        with transaction() as conn:
            rows = conn.execute(f"{_SELECT} WHERE session_id = %s AND user_id = %s", (session_id, user_id)).fetchall()
        return [_row(r) for r in rows]

    def add(self, values: dict) -> int:
        values = {k: Jsonb(v) if k in ("reasons", "sources", "number_check") and v is not None else v
                  for k, v in values.items()}
        names = list(values)
        with transaction() as conn:
            return int(conn.execute(
                f"INSERT INTO answer_feedback ({', '.join(names)}) VALUES ({', '.join(f'%({n})s' for n in names)}) "
                "ON CONFLICT (message_id, user_id) DO UPDATE SET rating = EXCLUDED.rating, reasons = EXCLUDED.reasons, "
                "comment = EXCLUDED.comment, updated_at = EXCLUDED.updated_at RETURNING feedback_id", values).fetchone()[0])

    def change(self, feedback_id, values: dict) -> bool:
        values = {k: Jsonb(v) if k == "reasons" else v for k, v in values.items()}
        with transaction() as conn:
            return conn.execute(
                f"UPDATE answer_feedback SET {', '.join(f'{n} = %({n})s' for n in values)} WHERE feedback_id = %(fid)s",
                {**values, "fid": feedback_id}).rowcount > 0

    def remove(self, message_id, user_id) -> bool:
        with transaction() as conn:
            return conn.execute("DELETE FROM answer_feedback WHERE message_id = %s AND user_id = %s",
                                (message_id, user_id)).rowcount > 0

    def page(self, page, page_size, **filters) -> tuple[list[dict], int]:
        where, params = _where(**filters)
        with transaction() as conn:
            total = int(conn.execute(f"SELECT COUNT(*) FROM answer_feedback WHERE {where}", params).fetchone()[0])
            rows = conn.execute(f"{_SELECT} WHERE {where} ORDER BY created_at DESC, feedback_id DESC "
                                "OFFSET %(skip)s LIMIT %(take)s",
                                {**params, "skip": (page - 1) * page_size, "take": page_size}).fetchall()
        return [_row(r) for r in rows], total

    def weekly(self, since, time_zone) -> list[tuple]:
        with transaction() as conn:
            return [(week, int(up), int(down)) for week, up, down in conn.execute(
                "SELECT date_trunc('week', created_at AT TIME ZONE %s)::date, COUNT(*) FILTER (WHERE rating = 'up'), "
                "COUNT(*) FILTER (WHERE rating = 'down') FROM answer_feedback WHERE created_at >= %s GROUP BY 1",
                (time_zone, since)).fetchall()]

    def documents(self) -> tuple[list[str], list[str]]:
        with transaction() as conn:
            rated = conn.execute("SELECT DISTINCT s->>'file_name' FROM answer_feedback f, jsonb_array_elements(f.sources) s "
                                 "WHERE f.rating = 'down' AND s->>'file_name' IS NOT NULL ORDER BY 1").fetchall()
            known = conn.execute("SELECT file_name FROM documents WHERE source_type = 'KNOWLEDGE' AND status = 'READY' "
                                 "ORDER BY file_name").fetchall()
        return [r[0] for r in rated], [r[0] for r in known]

    def purge(self, before) -> int:
        with transaction() as conn:
            return conn.execute("DELETE FROM answer_feedback WHERE created_at < %s", (before,)).rowcount
