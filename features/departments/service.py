"""Departments: reading and writing. No SQL here: see storage().departments (backend/storage/)."""
from __future__ import annotations

from backend.storage import storage
from backend.storage.errors import DuplicateDepartment  # noqa: F401  (used by the routers)


def list_departments() -> list[dict]:
    return storage().departments.list_all()


def get_department(department_id: int) -> dict | None:
    return storage().departments.get(department_id)


def find_department_by_name(name: str) -> dict | None:
    return storage().departments.find_by_name(name)


def create_department(name: str) -> dict:
    name = name.strip()
    if find_department_by_name(name):
        raise DuplicateDepartment(name)
    return get_department(storage().departments.insert(name))


def update_department(department_id: int, name: str | None, is_active: bool | None) -> dict | None:
    if name is not None:
        other = find_department_by_name(name)
        if other and other["department_id"] != department_id:
            raise DuplicateDepartment(name)
        name = name.strip()
    storage().departments.update(department_id, name, is_active)
    return get_department(department_id)
