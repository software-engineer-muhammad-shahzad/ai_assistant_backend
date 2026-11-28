"""Oracle: the departments table."""
from __future__ import annotations

import oracledb

from backend.storage.base import DepartmentStore
from backend.storage.errors import DuplicateDepartment
from backend.storage.oracle import tables as T
from backend.storage.oracle.connection import get_connection


def _department(row) -> dict:
    return {"department_id": int(row[0]), "name": row[1], "is_active": bool(row[2]),
            "user_count": int(row[3]) if len(row) > 3 else None}


class OracleDepartmentStore(DepartmentStore):
    def list_all(self) -> list[dict]:
        with get_connection() as conn:
            with conn.cursor() as cur:
                cur.execute(
                    f"SELECT d.department_id, d.name, d.is_active, "
                    f"(SELECT COUNT(*) FROM {T.USERS} u WHERE u.department_id = d.department_id) "
                    f"FROM {T.DEPARTMENTS} d ORDER BY d.name")
                return [_department(r) for r in cur.fetchall()]

    def get(self, department_id) -> dict | None:
        with get_connection() as conn:
            with conn.cursor() as cur:
                cur.execute(
                    f"SELECT department_id, name, is_active FROM {T.DEPARTMENTS} WHERE department_id = :id",
                    {"id": department_id})
                row = cur.fetchone()
        return _department(row) if row else None

    def find_by_name(self, name) -> dict | None:
        with get_connection() as conn:
            with conn.cursor() as cur:
                cur.execute(
                    f"SELECT department_id, name, is_active FROM {T.DEPARTMENTS} WHERE LOWER(name) = :n",
                    {"n": name.strip().lower()})
                row = cur.fetchone()
        return _department(row) if row else None

    def insert(self, name) -> int:
        with get_connection() as conn:
            with conn.cursor() as cur:
                new_id = cur.var(oracledb.DB_TYPE_NUMBER)
                try:
                    cur.execute(
                        f"INSERT INTO {T.DEPARTMENTS} (name) VALUES (:n) RETURNING department_id INTO :id",
                        {"n": name, "id": new_id})
                except oracledb.IntegrityError as exc:
                    raise DuplicateDepartment(name) from exc
            conn.commit()
        return int(new_id.getvalue()[0])

    def update(self, department_id, name, is_active) -> None:
        sets, binds = [], {"id": department_id}
        if name is not None:
            sets.append("name = :n")
            binds["n"] = name
        if is_active is not None:
            sets.append("is_active = :a")
            binds["a"] = int(is_active)
        if not sets:
            return
        with get_connection() as conn:
            with conn.cursor() as cur:
                try:
                    cur.execute(f"UPDATE {T.DEPARTMENTS} SET {', '.join(sets)} WHERE department_id = :id", binds)
                except oracledb.IntegrityError as exc:
                    raise DuplicateDepartment(name or "") from exc
            conn.commit()
