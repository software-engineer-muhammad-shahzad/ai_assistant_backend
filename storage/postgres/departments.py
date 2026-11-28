"""PostgreSQL: the departments table."""
from __future__ import annotations

from psycopg import errors

from backend.storage.base import DepartmentStore
from backend.storage.errors import DuplicateDepartment
from backend.storage.postgres.connection import transaction


def _department(row) -> dict:
    return {"department_id": int(row[0]), "name": row[1], "is_active": bool(row[2]),
            "user_count": int(row[3]) if len(row) > 3 else None}


class PostgresDepartmentStore(DepartmentStore):
    def list_all(self) -> list[dict]:
        with transaction() as conn:
            rows = conn.execute(
                "SELECT d.department_id, d.name, d.is_active, "
                "(SELECT COUNT(*) FROM app_users u WHERE u.department_id = d.department_id) "
                "FROM departments d ORDER BY d.name").fetchall()
        return [_department(r) for r in rows]

    def get(self, department_id) -> dict | None:
        with transaction() as conn:
            row = conn.execute("SELECT department_id, name, is_active FROM departments WHERE department_id = %s",
                               (department_id,)).fetchone()
        return _department(row) if row else None

    def find_by_name(self, name) -> dict | None:
        with transaction() as conn:
            row = conn.execute("SELECT department_id, name, is_active FROM departments WHERE LOWER(name) = %s",
                               (name.strip().lower(),)).fetchone()
        return _department(row) if row else None

    def insert(self, name) -> int:
        try:
            with transaction() as conn:
                return int(conn.execute("INSERT INTO departments (name) VALUES (%s) RETURNING department_id", (name,)).fetchone()[0])
        except errors.UniqueViolation as exc:
            raise DuplicateDepartment(name) from exc

    def update(self, department_id, name, is_active) -> None:
        sets, params = [], {"id": department_id}
        if name is not None:
            sets.append("name = %(n)s")
            params["n"] = name
        if is_active is not None:
            sets.append("is_active = %(a)s")
            params["a"] = bool(is_active)
        if not sets:
            return
        try:
            with transaction() as conn:
                conn.execute(f"UPDATE departments SET {', '.join(sets)} WHERE department_id = %(id)s", params)
        except errors.UniqueViolation as exc:
            raise DuplicateDepartment(name or "") from exc
