"""Oracle: the users table (see backend/sql/05_users_reset.sql). All timestamps are naive UTC."""
from __future__ import annotations

import oracledb

from backend.storage.base import USER_FIELDS, UserStore
from backend.storage.errors import DuplicateUser
from backend.storage.oracle import tables as T
from backend.storage.oracle.connection import get_connection

# column names allowed in the UPDATE (the caller's field names are checked against this list)
EDITABLE_FIELDS = {
    "first_name", "last_name", "department_id", "designation", "role", "is_active",
    "account_expires_at", "notes",
}


def _select(extra: str = "") -> str:
    return (
        "SELECT u.user_id, u.username, u.first_name, u.last_name, u.employee_no, u.department_id, "
        "d.name, u.designation, u.role, u.is_active, u.must_change_password, "
        "u.password_changed_at, u.failed_attempts, u.locked_until, u.account_expires_at, "
        "u.created_by, u.created_at, u.updated_at, u.last_login_at, u.notes, u.password_hash"
        f"{extra} FROM {T.USERS} u LEFT JOIN {T.DEPARTMENTS} d ON d.department_id = u.department_id"
    )


def _record(row) -> dict:
    data = dict(zip(USER_FIELDS, row[: len(USER_FIELDS)]))
    data["password_hash"] = row[len(USER_FIELDS)]
    data["is_active"] = bool(data["is_active"])
    data["must_change_password"] = bool(data["must_change_password"])
    data["failed_attempts"] = int(data["failed_attempts"] or 0)
    return data


def _fetch_one(where: str, binds: dict) -> dict | None:
    with get_connection() as conn:
        with conn.cursor() as cur:
            cur.execute(f"{_select()} WHERE {where}", binds)
            row = cur.fetchone()
    return _record(row) if row else None


class OracleUserStore(UserStore):
    def find_by_id(self, user_id) -> dict | None:
        return _fetch_one("u.user_id = :id", {"id": user_id})

    def find_by_username(self, username) -> dict | None:
        return _fetch_one("u.username = :u", {"u": username})

    def list_page(self, search, department_id, role, status, now, page, page_size):
        where, binds = ["1 = 1"], {"now": now}
        if search and search.strip():
            binds["q"] = f"%{search.strip().lower()}%"
            where.append(
                "(LOWER(u.employee_no) LIKE :q OR LOWER(u.first_name) LIKE :q OR LOWER(u.last_name) LIKE :q "
                "OR LOWER(u.first_name || ' ' || u.last_name) LIKE :q OR LOWER(u.designation) LIKE :q)"
            )
        if department_id is not None:
            where.append("u.department_id = :dept")
            binds["dept"] = department_id
        if role:
            where.append("u.role = :role")
            binds["role"] = role.upper()
        status_sql = {
            "active": "u.is_active = 1 AND (u.account_expires_at IS NULL OR u.account_expires_at > :now) "
                      "AND (u.locked_until IS NULL OR u.locked_until <= :now)",
            "disabled": "u.is_active = 0",
            "locked": "u.is_active = 1 AND u.locked_until > :now",
            "expired": "u.is_active = 1 AND u.account_expires_at <= :now",
        }
        if status:
            where.append(status_sql[status])
        where_sql = " AND ".join(where)

        extra = (
            f", (SELECT COUNT(*) FROM {T.AUDIT} a WHERE a.user_id = u.user_id AND a.action = 'CHAT_QUESTION')"
            f" , (SELECT COUNT(*) FROM {T.DOCUMENTS} x WHERE x.owner_user = u.username AND x.source_type = 'USER_UPLOAD')"
            f" , (SELECT MAX(g.valid_until) FROM {T.GRANTS} g WHERE g.user_id = u.user_id "
            "AND g.permission = 'MANAGE_KNOWLEDGE' AND g.revoked_at IS NULL "
            "AND g.valid_from <= :now AND g.valid_until > :now)"
        )
        with get_connection() as conn:
            with conn.cursor() as cur:
                cur.execute(f"SELECT COUNT(*) FROM {T.USERS} u WHERE {where_sql}",
                            {k: v for k, v in binds.items() if f":{k}" in where_sql})
                total = int(cur.fetchone()[0])
                cur.execute(
                    f"{_select(extra)} WHERE {where_sql} ORDER BY u.last_name, u.first_name, u.user_id "
                    "OFFSET :off ROWS FETCH NEXT :n ROWS ONLY",
                    {**binds, "off": (page - 1) * page_size, "n": page_size},
                )
                rows = cur.fetchall()
        records = []
        n = len(USER_FIELDS) + 1
        for row in rows:
            record = _record(row)
            record["question_count"] = int(row[n])
            record["upload_count"] = int(row[n + 1])
            record["knowledge_permission_until"] = row[n + 2]
            records.append(record)
        return records, total

    def counts(self, user_id, username) -> tuple[int, int]:
        with get_connection() as conn:
            with conn.cursor() as cur:
                cur.execute(
                    f"SELECT COUNT(*) FROM {T.AUDIT} WHERE user_id = :id AND action = 'CHAT_QUESTION'",
                    {"id": user_id},
                )
                questions = int(cur.fetchone()[0])
                cur.execute(
                    f"SELECT COUNT(*) FROM {T.DOCUMENTS} WHERE owner_user = :u AND source_type = 'USER_UPLOAD'",
                    {"u": username},
                )
                uploads = int(cur.fetchone()[0])
        return questions, uploads

    def insert(self, fields, now) -> int:
        with get_connection() as conn:
            with conn.cursor() as cur:
                user_id = cur.var(oracledb.DB_TYPE_NUMBER)
                try:
                    cur.execute(
                        f"INSERT INTO {T.USERS} (username, employee_no, first_name, last_name, department_id, "
                        "designation, password_hash, role, must_change_password, password_changed_at, "
                        "account_expires_at, created_by, created_at, notes) VALUES "
                        "(:e, :e, :fn, :ln, :dept, :des, :h, :r, :m, :now, :exp, :creator, :now, :notes) "
                        "RETURNING user_id INTO :id",
                        {"e": fields["employee_no"], "fn": fields["first_name"], "ln": fields["last_name"],
                         "dept": fields["department_id"], "des": fields["designation"],
                         "h": fields["password_hash"], "r": fields["role"],
                         "m": 1 if fields["must_change_password"] else 0, "now": now,
                         "exp": fields["account_expires_at"], "creator": fields["created_by"],
                         "notes": fields["notes"], "id": user_id},
                    )
                except oracledb.IntegrityError as exc:
                    if "ORA-00001" in str(exc):
                        raise DuplicateUser(fields["employee_no"]) from exc
                    raise
            conn.commit()
            return int(user_id.getvalue()[0])

    def update(self, user_id, fields, now) -> None:
        sets, binds = [], {"id": user_id, "now": now}
        for name, value in fields.items():
            if name not in EDITABLE_FIELDS:
                raise ValueError(f"cannot update {name}")
            sets.append(f"{name} = :{name}")
            binds[name] = int(value) if name == "is_active" else value
        if not sets:
            return
        with get_connection() as conn:
            with conn.cursor() as cur:
                cur.execute(
                    f"UPDATE {T.USERS} SET {', '.join(sets)}, updated_at = :now WHERE user_id = :id", binds)
            conn.commit()

    def set_password(self, user_id, password_hash, must_change, now) -> None:
        with get_connection() as conn:
            with conn.cursor() as cur:
                # a Python datetime is sent as a DATE (whole seconds) unless told otherwise;
                # the session check needs the fractions of the second
                cur.setinputsizes(now=oracledb.DB_TYPE_TIMESTAMP)
                cur.execute(
                    f"UPDATE {T.USERS} SET password_hash = :h, must_change_password = :m, "
                    "password_changed_at = :now, updated_at = :now, failed_attempts = 0, locked_until = NULL "
                    "WHERE user_id = :id",
                    {"h": password_hash, "m": 1 if must_change else 0, "now": now, "id": user_id},
                )
            conn.commit()

    def unlock(self, user_id, now) -> None:
        with get_connection() as conn:
            with conn.cursor() as cur:
                cur.execute(
                    f"UPDATE {T.USERS} SET failed_attempts = 0, locked_until = NULL, updated_at = :now "
                    "WHERE user_id = :id", {"now": now, "id": user_id})
            conn.commit()

    def record_failure(self, user_id, max_attempts, lock_until) -> None:
        with get_connection() as conn:
            with conn.cursor() as cur:
                cur.execute(
                    f"UPDATE {T.USERS} SET "
                    "locked_until = CASE WHEN failed_attempts + 1 >= :max THEN :until ELSE locked_until END, "
                    "failed_attempts = CASE WHEN failed_attempts + 1 >= :max THEN 0 ELSE failed_attempts + 1 END "
                    "WHERE user_id = :id",
                    {"max": max_attempts, "until": lock_until, "id": user_id},
                )
            conn.commit()

    def record_success(self, user_id, now) -> None:
        with get_connection() as conn:
            with conn.cursor() as cur:
                cur.execute(
                    f"UPDATE {T.USERS} SET failed_attempts = 0, locked_until = NULL, "
                    "last_login_at = :now WHERE user_id = :id",
                    {"now": now, "id": user_id},
                )
            conn.commit()

    def replace_hash(self, user_id, password_hash) -> None:
        with get_connection() as conn:
            with conn.cursor() as cur:
                cur.execute(f"UPDATE {T.USERS} SET password_hash = :h WHERE user_id = :id",
                            {"h": password_hash, "id": user_id})
            conn.commit()

    def count_other_active_admins(self, exclude_user_id, now) -> int:
        with get_connection() as conn:
            with conn.cursor() as cur:
                cur.execute(
                    f"SELECT COUNT(*) FROM {T.USERS} WHERE role = 'ADMIN' AND is_active = 1 "
                    "AND (account_expires_at IS NULL OR account_expires_at > :now) AND user_id <> :id",
                    {"now": now, "id": exclude_user_id},
                )
                return int(cur.fetchone()[0])
