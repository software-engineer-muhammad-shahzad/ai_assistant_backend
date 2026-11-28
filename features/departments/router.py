"""/api/departments - departments (ADMIN only)."""
from __future__ import annotations

from functools import partial

from fastapi import APIRouter, Depends, HTTPException
from pydantic import BaseModel, Field

from backend.core.http import db_call
from backend.features.auth.deps import require_admin
from backend.features.departments import service as dept_service
from backend.features.users.models import User
from backend.storage.errors import DuplicateDepartment

router = APIRouter(tags=["departments"])

_db = partial(db_call, conflicts={DuplicateDepartment: "A department with that name already exists."})


class DepartmentCreate(BaseModel):
    name: str = Field(min_length=1, max_length=150)


class DepartmentUpdate(BaseModel):
    name: str | None = Field(default=None, min_length=1, max_length=150)
    is_active: bool | None = None


@router.get("/departments")
def list_departments(_: User = Depends(require_admin)) -> list[dict]:
    return _db(dept_service.list_departments)


@router.post("/departments", status_code=201)
def create_department(body: DepartmentCreate, _: User = Depends(require_admin)) -> dict:
    name = body.name.strip()
    if not name:
        raise HTTPException(status_code=422, detail="name cannot be empty.")
    return _db(dept_service.create_department, name)


@router.patch("/departments/{department_id}")
def update_department(department_id: int, body: DepartmentUpdate, _: User = Depends(require_admin)) -> dict:
    if _db(dept_service.get_department, department_id) is None:
        raise HTTPException(status_code=404, detail="Department not found.")
    name = body.name.strip() if body.name is not None else None
    if body.name is not None and not name:
        raise HTTPException(status_code=422, detail="name cannot be empty.")
    return _db(dept_service.update_department, department_id, name, body.is_active)
