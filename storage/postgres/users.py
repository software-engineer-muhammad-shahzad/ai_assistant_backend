"""PostgreSQL: the users table (see backend/sql/postgres/01_departments_users.sql). All timestamps are naive UTC.

The flags are booleans."""
from __future__ import annotations

from psycopg import errors

from backend.storage.base import USER_FIELDS, UserStore
from backend.storage.errors import DuplicateUser
from backend.storage.postgres.connection import transaction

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
        f"{extra} FROM app_users u LEFT JOIN departments d ON d.department_id = u.department_id"
    )


def _record(row) -> dict:
    data = dict(zip(USER_FIELDS, row[: len(USER_FIELDS)]))
    data["password_hash"] = row[len(USER_FIELDS)]
    data["is_active"] = bool(data["is_active"])
    data["must_change_password"] = bool(data["must_change_password"])
    data["failed_attempts"] = int(data["failed_attempts"] or 0)
    return data


def _fetch_one(where: str, params: dict) -> dict | None:
    with transaction() as conn:
        row = conn.execute(f"{_select()} WHERE {where}", params).fetchone()
    return _record(row) if row else None


class PostgresUserStore(UserStore):
    def find_by_id(self, user_id) -> dict | None:
        return _fetch_one("u.user_id = %(id)s", {"id": user_id})

    def find_by_username(self, username) -> dict | None:
        return _fetch_one("u.username = %(u)s", {"u": username})

    def list_page(self, search, department_id, role, status, now, page, page_size):
        where, params = ["true"], {"now": now}
        if search and search.strip():
            params["q"] = f"%{search.strip().lower()}%"
            where.append(
                "(LOWER(u.employee_no) LIKE %(q)s OR LOWER(u.first_name) LIKE %(q)s OR LOWER(u.last_name) LIKE %(q)s "
                "OR LOWER(u.first_name || ' ' || u.last_name) LIKE %(q)s OR LOWER(u.designation) LIKE %(q)s)"
            )
        if department_id is not None:
            where.append("u.department_id = %(dept)s")
            params["dept"] = department_id
        if role:
            where.append("u.role = %(role)s")
            params["role"] = role.upper()
        status_sql = {
            "active": "u.is_active AND (u.account_expires_at IS NULL OR u.account_expires_at > %(now)s) "
                      "AND (u.locked_until IS NULL OR u.locked_until <= %(now)s)",
            "disabled": "NOT u.is_active",
            "locked": "u.is_active AND u.locked_until > %(now)s",
            "expired": "u.is_active AND u.account_expires_at <= %(now)s",
        }
        if status:
            where.append(status_sql[status])
        where_sql = " AND ".join(where)

        extra = (
            ", (SELECT COUNT(*) FROM audit_log a WHERE a.user_id = u.user_id AND a.action = 'CHAT_QUESTION')"
            ", (SELECT COUNT(*) FROM documents x WHERE x.owner_user = u.username AND x.source_type = 'USER_UPLOAD')"
            ", (SELECT MAX(g.valid_until) FROM user_permissions g WHERE g.user_id = u.user_id "
            "AND g.permission = 'MANAGE_KNOWLEDGE' AND g.revoked_at IS NULL "
            "AND g.valid_from <= %(now)s AND g.valid_until > %(now)s)"
        )
        with transaction() as conn:
            total = int(conn.execute(f"SELECT COUNT(*) FROM app_users u WHERE {where_sql}", params).fetchone()[0])
            rows = conn.execute(
                f"{_select(extra)} WHERE {where_sql} ORDER BY u.last_name, u.first_name, u.user_id "
                "OFFSET %(off)s ROWS FETCH NEXT %(n)s ROWS ONLY",
                {**params, "off": (page - 1) * page_size, "n": page_size}).fetchall()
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
        with transaction() as conn:
            questions = int(conn.execute("SELECT COUNT(*) FROM audit_log WHERE user_id = %s AND action = 'CHAT_QUESTION'",
                                         (user_id,)).fetchone()[0])
            uploads = int(conn.execute("SELECT COUNT(*) FROM documents WHERE owner_user = %s AND source_type = 'USER_UPLOAD'",
                                       (username,)).fetchone()[0])
        return questions, uploads

    def insert(self, fields, now) -> int:
        try:
            with transaction() as conn:
                return int(conn.execute(
                    "INSERT INTO app_users (username, employee_no, first_name, last_name, department_id, designation, "
                    "password_hash, role, must_change_password, password_changed_at, account_expires_at, created_by, "
                    "created_at, notes) VALUES (%(e)s, %(e)s, %(fn)s, %(ln)s, %(dept)s, %(des)s, %(h)s, %(r)s, %(m)s, "
                    "%(now)s, %(exp)s, %(creator)s, %(now)s, %(notes)s) RETURNING user_id",
                    {"e": fields["employee_no"], "fn": fields["first_name"], "ln": fields["last_name"],
                     "dept": fields["department_id"], "des": fields["designation"], "h": fields["password_hash"],
                     "r": fields["role"], "m": bool(fields["must_change_password"]), "now": now,
                     "exp": fields["account_expires_at"], "creator": fields["created_by"],
                     "notes": fields["notes"]}).fetchone()[0])
        except errors.UniqueViolation as exc:
            raise DuplicateUser(fields["employee_no"]) from exc

    def update(self, user_id, fields, now) -> None:
        sets, params = [], {"id": user_id, "now": now}
        for name, value in fields.items():
            if name not in EDITABLE_FIELDS:
                raise ValueError(f"cannot update {name}")
            sets.append(f"{name} = %({name})s")
            params[name] = bool(value) if name == "is_active" else value
        if not sets:
            return
        with transaction() as conn:
            conn.execute(f"UPDATE app_users SET {', '.join(sets)}, updated_at = %(now)s WHERE user_id = %(id)s", params)

    def set_password(self, user_id, password_hash, must_change, now) -> None:
        with transaction() as conn:
            conn.execute(
                "UPDATE app_users SET password_hash = %(h)s, must_change_password = %(m)s, password_changed_at = %(now)s, "
                "updated_at = %(now)s, failed_attempts = 0, locked_until = NULL WHERE user_id = %(id)s",
                {"h": password_hash, "m": bool(must_change), "now": now, "id": user_id})

    def unlock(self, user_id, now) -> None:
        with transaction() as conn:
            conn.execute("UPDATE app_users SET failed_attempts = 0, locked_until = NULL, updated_at = %s WHERE user_id = %s",
                         (now, user_id))

    def record_failure(self, user_id, max_attempts, lock_until) -> None:
        with transaction() as conn:
            conn.execute(
                "UPDATE app_users SET "
                "locked_until = CASE WHEN failed_attempts + 1 >= %(max)s::int THEN %(until)s::timestamptz ELSE locked_until END, "
                "failed_attempts = CASE WHEN failed_attempts + 1 >= %(max)s::int THEN 0 ELSE failed_attempts + 1 END "
                "WHERE user_id = %(id)s", {"max": max_attempts, "until": lock_until, "id": user_id})

    def record_success(self, user_id, now) -> None:
        with transaction() as conn:
            conn.execute("UPDATE app_users SET failed_attempts = 0, locked_until = NULL, last_login_at = %s WHERE user_id = %s",
                         (now, user_id))

    def replace_hash(self, user_id, password_hash) -> None:
        with transaction() as conn:
            conn.execute("UPDATE app_users SET password_hash = %s WHERE user_id = %s", (password_hash, user_id))

    def count_other_active_admins(self, exclude_user_id, now) -> int:
        with transaction() as conn:
            return int(conn.execute(
                "SELECT COUNT(*) FROM app_users WHERE role = 'ADMIN' AND is_active "
                "AND (account_expires_at IS NULL OR account_expires_at > %s) AND user_id <> %s",
                (now, exclude_user_id)).fetchone()[0])

    def history(self, user_id, username) -> dict:
        with transaction() as conn:
            def one(sql, *params):
                return int(conn.execute(sql, params).fetchone()[0])
            return {
                "chats": one("SELECT COUNT(*) FROM chat_sessions WHERE user_id = %s", user_id),
                "uploads": one("SELECT COUNT(*) FROM documents WHERE owner_user = %s", username),
                "grants": one("SELECT COUNT(*) FROM user_permissions WHERE user_id = %s OR granted_by = %s OR revoked_by = %s",
                              user_id, user_id, user_id),
                "audit": one("SELECT COUNT(*) FROM audit_log WHERE user_id = %s OR (target_type = 'USER' AND target_id = %s "
                             "AND action <> 'USER_CREATED')", user_id, str(user_id)),
                "created_users": one("SELECT COUNT(*) FROM app_users WHERE created_by = %s", user_id),
            }

    def delete(self, user_id) -> bool:
        with transaction() as conn:
            return conn.execute("DELETE FROM app_users WHERE user_id = %s", (user_id,)).rowcount > 0
