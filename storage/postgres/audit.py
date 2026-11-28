"""PostgreSQL: the audit log table (details is jsonb). Times are naive UTC.

Same behaviour and return shapes as backend/storage/oracle/audit.py. The archive delete runs in batches inside ONE
transaction: a failure in any batch rolls everything back, so a month is never left half-deleted."""
from __future__ import annotations

import json
from datetime import datetime
from typing import Iterator

from psycopg.types.json import Jsonb

from backend.storage.base import AUDIT_COLUMNS, AuditStore
from backend.storage.postgres.connection import transaction

DELETE_BATCH = 5000          # rows per DELETE statement of the archive delete (all batches: one transaction)


def _where(user=None, department_id=None, action=None, date_from=None, date_to=None, success=None,
           user_id=None, involving_user=None) -> tuple[str, dict]:
    where, params = ["true"], {}
    if user and user.strip():
        where.append("LOWER(a.username) LIKE %(uname)s")
        params["uname"] = f"%{user.strip().lower()}%"
    if user_id is not None:
        where.append("a.user_id = %(auid)s")
        params["auid"] = user_id
    if involving_user is not None:   # actions BY the user or done TO the user
        where.append("(a.user_id = %(iu)s OR (a.target_type = 'USER' AND a.target_id = %(iut)s) "
                     "OR (a.target_type = 'PERMISSION' AND a.details->>'user_id' = %(iut)s))")
        params["iu"], params["iut"] = involving_user[0], str(involving_user[1])
    if department_id is not None:
        where.append("a.user_id IN (SELECT user_id FROM app_users WHERE department_id = %(dept)s)")
        params["dept"] = department_id
    if action:
        where.append("a.action = %(action)s")
        params["action"] = action.upper()
    if date_from:
        where.append("a.event_time >= %(dfrom)s")
        params["dfrom"] = date_from
    if date_to:
        where.append("a.event_time < %(dto)s")
        params["dto"] = date_to
    if success is not None:
        where.append("a.success = %(ok)s")
        params["ok"] = bool(success)
    return " AND ".join(where), params


def _select() -> str:
    """The columns of an audit row, plus the person's full name and department (looked up from the user id)."""
    return (
        f"SELECT {', '.join('a.' + c for c in AUDIT_COLUMNS)}, "
        "(SELECT TRIM(u.first_name || ' ' || u.last_name) FROM app_users u WHERE u.user_id = a.user_id), "
        "(SELECT d.name FROM app_users u JOIN departments d ON d.department_id = u.department_id WHERE u.user_id = a.user_id)"
    )


def _row(row) -> dict:
    data = dict(zip(AUDIT_COLUMNS, row[: len(AUDIT_COLUMNS)]))
    data["audit_id"] = int(data["audit_id"])
    data["success"] = bool(data["success"])
    data["full_name"], data["department"] = row[-2], row[-1]
    return data


class PostgresAuditStore(AuditStore):
    def write(self, row: dict) -> None:
        details = row["details"]
        if isinstance(details, str):
            details = json.loads(details) if details else None       # the caller gives JSON text; jsonb stores it parsed
        with transaction() as conn:
            conn.execute(
                "INSERT INTO audit_log (event_time, user_id, username, user_role, action, target_type, target_id, success, "
                "details, ip_address, user_agent) VALUES (%(t)s, %(aid)s, %(uname)s, %(role)s, %(action)s, %(tt)s, %(tid)s, "
                "%(ok)s, %(details)s, %(ip)s, %(ua)s)",
                {"t": row["event_time"], "aid": row["user_id"], "uname": row["username"], "role": row["user_role"],
                 "action": row["action"], "tt": row["target_type"], "tid": row["target_id"], "ok": bool(row["success"]),
                 "details": None if details is None else Jsonb(details), "ip": row["ip_address"], "ua": row["user_agent"]})

    def query(self, page: int, page_size: int, filters: dict) -> tuple[list[dict], int]:
        where, params = _where(**filters)
        with transaction() as conn:
            total = int(conn.execute(f"SELECT COUNT(*) FROM audit_log a WHERE {where}", params).fetchone()[0])
            rows = conn.execute(
                f"{_select()} FROM audit_log a WHERE {where} ORDER BY a.event_time DESC, a.audit_id DESC "
                "OFFSET %(off)s ROWS FETCH NEXT %(n)s ROWS ONLY",
                {**params, "off": (page - 1) * page_size, "n": page_size}).fetchall()
        return [_row(r) for r in rows], total

    def iter_all(self, batch: int, filters: dict) -> Iterator[dict]:
        where, params = _where(**filters)
        with transaction() as conn:
            with conn.cursor(name="audit_export") as cur:         # a server-side cursor: the rows are streamed
                cur.itersize = batch
                cur.execute(f"{_select()} FROM audit_log a WHERE {where} ORDER BY a.event_time DESC, a.audit_id DESC", params)
                for row in cur:
                    yield _row(row)

    def month_summary(self, before: datetime) -> list[dict]:
        with transaction() as conn:
            rows = conn.execute(
                "SELECT to_char(event_time, 'YYYY-MM') AS month, COUNT(*) FROM audit_log WHERE event_time < %s "
                "GROUP BY 1 ORDER BY 1", (before,)).fetchall()
        return [{"month": m, "records": int(n)} for m, n in rows]

    def count_range(self, start: datetime, end: datetime) -> int:
        with transaction() as conn:
            return int(conn.execute("SELECT COUNT(*) FROM audit_log WHERE event_time >= %s AND event_time < %s",
                                    (start, end)).fetchone()[0])

    def iter_range(self, start: datetime, end: datetime, batch: int) -> Iterator[dict]:
        with transaction() as conn:
            with conn.cursor(name="audit_archive") as cur:
                cur.itersize = batch
                cur.execute(f"{_select()} FROM audit_log a WHERE a.event_time >= %s AND a.event_time < %s "
                            "ORDER BY a.event_time, a.audit_id", (start, end))
                for row in cur:
                    yield _row(row)

    def delete_range(self, start: datetime, end: datetime) -> int:
        removed = 0
        with transaction() as conn:          # every batch in ONE transaction: all or nothing
            while True:
                done = conn.execute(
                    "DELETE FROM audit_log WHERE audit_id IN (SELECT audit_id FROM audit_log "
                    "WHERE event_time >= %s AND event_time < %s ORDER BY audit_id LIMIT %s)",
                    (start, end, DELETE_BATCH)).rowcount
                removed += done
                if done < DELETE_BATCH:
                    return removed
