"""Oracle: the audit log table (details is a CLOB with an IS JSON check). Times are UTC."""
from __future__ import annotations

from datetime import datetime
from typing import Iterator

import oracledb

from backend.storage.base import AUDIT_COLUMNS, AuditStore
from backend.storage.oracle import tables as T
from backend.storage.oracle.connection import get_connection


def _where(user=None, department_id=None, action=None, date_from=None, date_to=None, success=None,
           user_id=None, involving_user=None) -> tuple[str, dict]:
    where, binds = ["1 = 1"], {}
    if user and user.strip():
        where.append("LOWER(a.username) LIKE :uname")
        binds["uname"] = f"%{user.strip().lower()}%"
    if user_id is not None:
        where.append("a.user_id = :auid")
        binds["auid"] = user_id
    if involving_user is not None:   # actions BY the user or done TO the user
        where.append("(a.user_id = :iu OR (a.target_type = 'USER' AND a.target_id = :iut) "
                     "OR (a.target_type = 'PERMISSION' AND JSON_VALUE(a.details, '$.user_id') = :iut))")
        binds["iu"], binds["iut"] = involving_user[0], str(involving_user[1])
    if department_id is not None:
        where.append(f"a.user_id IN (SELECT user_id FROM {T.USERS} WHERE department_id = :dept)")
        binds["dept"] = department_id
    if action:
        where.append("a.action = :action")
        binds["action"] = action.upper()
    if date_from:
        where.append("a.event_time >= :dfrom")
        binds["dfrom"] = date_from
    if date_to:
        where.append("a.event_time < :dto")
        binds["dto"] = date_to
    if success is not None:
        where.append("a.success = :ok")
        binds["ok"] = 1 if success else 0
    return " AND ".join(where), binds


def _who_columns() -> str:
    """The person's full name and department, looked up from the user id."""
    return (
        f", (SELECT TRIM(u.first_name || ' ' || u.last_name) FROM {T.USERS} u WHERE u.user_id = a.user_id)"
        f", (SELECT d.name FROM {T.USERS} u JOIN {T.DEPARTMENTS} d ON d.department_id = u.department_id "
        "WHERE u.user_id = a.user_id)"
    )


def _row(row) -> dict:
    data = dict(zip(AUDIT_COLUMNS, row[: len(AUDIT_COLUMNS)]))
    data["audit_id"] = int(data["audit_id"])
    data["success"] = bool(data["success"])
    data["full_name"], data["department"] = row[-2], row[-1]
    return data


def _select() -> str:
    return f"SELECT {', '.join('a.' + c for c in AUDIT_COLUMNS)}{_who_columns()}"


class OracleAuditStore(AuditStore):
    def write(self, row: dict) -> None:
        with get_connection() as conn:
            with conn.cursor() as cur:
                cur.setinputsizes(details=oracledb.DB_TYPE_CLOB)
                cur.execute(
                    f"INSERT INTO {T.AUDIT} (event_time, user_id, username, user_role, action, "
                    "target_type, target_id, success, details, ip_address, user_agent) VALUES "
                    "(:t, :aid, :uname, :role, :action, :tt, :tid, :ok, :details, :ip, :ua)",
                    {"t": row["event_time"], "aid": row["user_id"], "uname": row["username"],
                     "role": row["user_role"], "action": row["action"], "tt": row["target_type"],
                     "tid": row["target_id"], "ok": 1 if row["success"] else 0,
                     "details": row["details"], "ip": row["ip_address"], "ua": row["user_agent"]},
                )
            conn.commit()

    def query(self, page: int, page_size: int, filters: dict) -> tuple[list[dict], int]:
        where, binds = _where(**filters)
        with get_connection() as conn:
            with conn.cursor() as cur:
                cur.execute(f"SELECT COUNT(*) FROM {T.AUDIT} a WHERE {where}", binds)
                total = int(cur.fetchone()[0])
                cur.execute(
                    f"{_select()} FROM {T.AUDIT} a WHERE {where} "
                    "ORDER BY a.event_time DESC, a.audit_id DESC OFFSET :off ROWS FETCH NEXT :n ROWS ONLY",
                    {**binds, "off": (page - 1) * page_size, "n": page_size})
                return [_row(r) for r in cur.fetchall()], total

    def iter_all(self, batch: int, filters: dict) -> Iterator[dict]:
        where, binds = _where(**filters)
        with get_connection() as conn:
            with conn.cursor() as cur:
                cur.arraysize = batch
                cur.execute(
                    f"{_select()} FROM {T.AUDIT} a WHERE {where} "
                    "ORDER BY a.event_time DESC, a.audit_id DESC", binds)
                while rows := cur.fetchmany(batch):
                    for r in rows:
                        yield _row(r)

    def month_summary(self, before: datetime) -> list[dict]:
        with get_connection() as conn:
            with conn.cursor() as cur:
                cur.execute(
                    f"SELECT TO_CHAR(event_time, 'YYYY-MM'), COUNT(*) FROM {T.AUDIT} WHERE event_time < :b "
                    "GROUP BY TO_CHAR(event_time, 'YYYY-MM') ORDER BY 1", {"b": before})
                return [{"month": m, "records": int(n)} for m, n in cur.fetchall()]

    def count_range(self, start: datetime, end: datetime) -> int:
        with get_connection() as conn:
            with conn.cursor() as cur:
                cur.execute(f"SELECT COUNT(*) FROM {T.AUDIT} WHERE event_time >= :a AND event_time < :b",
                            {"a": start, "b": end})
                return int(cur.fetchone()[0])

    def iter_range(self, start: datetime, end: datetime, batch: int) -> Iterator[dict]:
        with get_connection() as conn:
            with conn.cursor() as cur:
                cur.arraysize = batch
                cur.execute(
                    f"{_select()} FROM {T.AUDIT} a WHERE a.event_time >= :a AND a.event_time < :b "
                    "ORDER BY a.event_time, a.audit_id", {"a": start, "b": end})
                while rows := cur.fetchmany(batch):
                    for r in rows:
                        yield _row(r)

    def delete_range(self, start: datetime, end: datetime) -> int:
        with get_connection() as conn:
            with conn.cursor() as cur:
                cur.execute(f"DELETE FROM {T.AUDIT} WHERE event_time >= :a AND event_time < :b", {"a": start, "b": end})
                removed = cur.rowcount
            conn.commit()
        return removed
