"""/api/users - user management (ADMIN only)."""
from __future__ import annotations

from datetime import datetime
from functools import partial
from typing import Literal

from fastapi import APIRouter, Depends, HTTPException, Query, Request
from pydantic import BaseModel, Field

from backend.core.http import Paging, db_call, page_of, paging
from backend.core.timeutil import to_utc_naive, utcnow
from backend.features.audit import service as audit_log
from backend.features.audit.service import audit
from backend.features.auth import passwords, sessions
from backend.features.auth.deps import require_admin
from backend.features.auth.provider import get_provider
from backend.features.departments import service as dept_service
from backend.features.permissions import service as permissions_service
from backend.features.users import service as user_service
from backend.features.users.lookup import target_user
from backend.features.users.models import User
from backend.storage import storage
from backend.storage.errors import DuplicateUser

router = APIRouter(prefix="/users", tags=["users"])

PROFILE_FIELDS = ("first_name", "last_name", "department_id", "designation", "account_expires_at", "notes")


class CreateUserRequest(BaseModel):
    employee_no: str = Field(min_length=3, max_length=50, description="Also the login name")
    first_name: str = Field(min_length=1, max_length=100)
    last_name: str = Field(min_length=1, max_length=100)
    department_id: int
    designation: str = Field(min_length=1, max_length=150)
    role: Literal["ADMIN", "USER"] = "USER"
    # The temporary password. Leave empty to get a generated one (shown once).
    password: str | None = Field(default=None, max_length=256)
    account_expires_at: datetime | None = None
    notes: str | None = Field(default=None, max_length=1000)


class UpdateUserRequest(BaseModel):
    first_name: str | None = Field(default=None, max_length=100)
    last_name: str | None = Field(default=None, max_length=100)
    department_id: int | None = None
    designation: str | None = Field(default=None, max_length=150)
    role: Literal["ADMIN", "USER"] | None = None
    is_active: bool | None = None
    account_expires_at: datetime | None = None   # send null to remove the expiry
    notes: str | None = Field(default=None, max_length=1000)


class ResetPasswordRequest(BaseModel):
    password: str | None = Field(default=None, max_length=256)


_db = partial(db_call, conflicts={DuplicateUser: "That employee number already exists."})


def _require_local_passwords() -> None:
    if not get_provider().supports_password_change:
        raise HTTPException(status_code=400, detail="Passwords are managed outside this application.")


def _check_department(department_id: int) -> None:
    dept = _db(dept_service.get_department, department_id)
    if dept is None:
        raise HTTPException(status_code=422, detail="Unknown department_id.")
    if not dept["is_active"]:
        raise HTTPException(status_code=422, detail="That department is not active.")


def _clean(value: str | None, field: str) -> str:
    value = (value or "").strip()
    if not value:
        raise HTTPException(status_code=422, detail=f"{field} cannot be empty.")
    return value


def _guard_last_admin(target: User, admin: User, *, new_role: str, new_active: bool,
                      new_expires: datetime | None) -> None:
    """Rules: nobody removes their own ADMIN role; the last active ADMIN cannot be
    disabled, demoted or expired."""
    if target.user_id == admin.user_id and target.is_admin and new_role != "ADMIN":
        raise HTTPException(status_code=400, detail="You cannot remove your own admin role.")
    was_active_admin = target.is_admin and target.is_active and not target.is_expired
    stays_active_admin = (new_role == "ADMIN" and new_active
                          and not (new_expires and new_expires <= utcnow()))
    if was_active_admin and not stays_active_admin and _db(user_service.count_other_active_admins, target.user_id) == 0:
        raise HTTPException(
            status_code=400,
            detail="This is the last active administrator. Create or enable another administrator first.",
        )


# ------------------------------------------------------------------- list / read

@router.get("")
def list_users(
    search: str | None = Query(None, description="employee no, name or designation"),
    department_id: int | None = None,
    role: Literal["ADMIN", "USER"] | None = None,
    status: Literal["active", "disabled", "locked", "expired"] | None = None,
    at: Paging = Depends(paging),
    _: User = Depends(require_admin),
) -> dict:
    items, total = _db(user_service.list_users, search, department_id, role, status, at.page, at.page_size)
    return page_of(items, total, at.page, at.page_size)


@router.get("/{user_id}")
def get_user(user_id: int, _: User = Depends(require_admin)) -> dict:
    user = target_user(user_id)
    grant = _db(permissions_service.active_grant, user_id)
    history = _db(user_service.history, user)
    return {"user": user.public(), **_db(user_service.counts, user), "active_permission": grant,
            "history": history, "can_delete": not any(history.values())}


@router.get("/{user_id}/activity")
def user_activity(user_id: int, at: Paging = Depends(paging), _: User = Depends(require_admin)) -> dict:
    """What the user did, and what was done to them (newest first)."""
    user = target_user(user_id)
    items, total = _db(audit_log.query, at.page, at.page_size, user=None, department_id=None, action=None,
                       date_from=None, date_to=None, success=None,
                       involving_user=(user.user_id, user.user_id))
    return page_of(items, total, at.page, at.page_size)


@router.get("/{user_id}/documents")
def user_documents(user_id: int, at: Paging = Depends(paging), _: User = Depends(require_admin)) -> dict:
    """The user's own (chat) documents."""
    user = target_user(user_id)
    items, total = _db(storage().documents.list_own_page, user.username, at.page, at.page_size)
    return page_of(items, total, at.page, at.page_size)


# ------------------------------------------------------------------ create / edit

@router.post("", status_code=201)
def create_user(body: CreateUserRequest, request: Request, admin: User = Depends(require_admin)) -> dict:
    _require_local_passwords()
    employee_no = user_service.normalize_username(body.employee_no)
    if not user_service.EMPLOYEE_NO_RE.match(employee_no):
        raise HTTPException(status_code=422,
                            detail="Employee number: 3-50 characters; letters, numbers and . _ @ - only.")
    _check_department(body.department_id)
    first, last, designation = (_clean(body.first_name, "first_name"), _clean(body.last_name, "last_name"),
                                _clean(body.designation, "designation"))
    expires = to_utc_naive(body.account_expires_at)
    if expires and expires <= utcnow():
        raise HTTPException(status_code=422, detail="account_expires_at must be in the future.")
    generated = body.password is None
    password = body.password or passwords.generate_password()
    problem = passwords.check_rules(password, employee_no)
    if problem:
        raise HTTPException(status_code=422, detail=problem)

    try:
        user = _db(user_service.create_user, employee_no, first, last, body.department_id, designation,
                   passwords.hash_password(password), body.role, True, expires,
                   (body.notes or "").strip() or None, admin.user_id)
    except HTTPException as exc:
        audit(request, admin, "USER_CREATED", "USER", employee_no, False, {"error": exc.detail})
        raise
    audit(request, admin, "USER_CREATED", "USER", user.user_id,
          True, {"employee_no": user.employee_no, "role": user.role, "department_id": user.department_id})
    result = {"user": user.public()}
    if generated:
        result["temporary_password"] = password  # shown once, never stored in plain text
    return result


@router.patch("/{user_id}")
def update_user(user_id: int, body: UpdateUserRequest, request: Request,
                admin: User = Depends(require_admin)) -> dict:
    sent = body.model_fields_set
    target = target_user(user_id)
    changes: dict = {}

    for field in ("first_name", "last_name", "designation"):
        if field in sent:
            changes[field] = _clean(getattr(body, field), field)
    if "department_id" in sent:
        if body.department_id is None:
            raise HTTPException(status_code=422, detail="department_id cannot be empty.")
        _check_department(body.department_id)
        changes["department_id"] = body.department_id
    if "role" in sent:
        if body.role is None:
            raise HTTPException(status_code=422, detail="role cannot be empty.")
        changes["role"] = body.role
    if "is_active" in sent:
        if body.is_active is None:
            raise HTTPException(status_code=422, detail="is_active cannot be empty.")
        changes["is_active"] = body.is_active
    if "account_expires_at" in sent:
        changes["account_expires_at"] = to_utc_naive(body.account_expires_at)
    if "notes" in sent:
        changes["notes"] = (body.notes or "").strip() or None

    new_role = changes.get("role", target.role)
    new_active = changes.get("is_active", target.is_active)
    new_expires = changes["account_expires_at"] if "account_expires_at" in changes else target.account_expires_at
    _guard_last_admin(target, admin, new_role=new_role, new_active=new_active, new_expires=new_expires)

    # only what really changes
    effective = {k: v for k, v in changes.items() if getattr(target, k) != v}
    updated = _db(user_service.update_user, user_id, **effective) if effective else target

    if "role" in effective:
        audit(request, admin, "ROLE_CHANGED", "USER", user_id, True,
              {"from": target.role, "to": effective["role"]})
    if "is_active" in effective:
        if not effective["is_active"]:
            _db(sessions.end_all, user_id)
        audit(request, admin, "USER_ENABLED" if effective["is_active"] else "USER_DISABLED", "USER", user_id)
    profile = [f for f in effective if f in PROFILE_FIELDS]
    if profile:
        audit(request, admin, "USER_UPDATED", "USER", user_id, True, {"fields": profile})
    return {"user": updated.public()}


def _set_active(user_id: int, active: bool, request: Request, admin: User) -> dict:
    target = target_user(user_id)
    _guard_last_admin(target, admin, new_role=target.role, new_active=active,
                      new_expires=target.account_expires_at)
    if target.is_active != active:
        target = _db(user_service.update_user, user_id, is_active=active)
        if not active:
            _db(sessions.end_all, user_id)      # a person who is logged in is logged out at the next request
        audit(request, admin, "USER_ENABLED" if active else "USER_DISABLED", "USER", user_id)
    return {"user": target.public()}


@router.post("/{user_id}/disable")
def disable_user(user_id: int, request: Request, admin: User = Depends(require_admin)) -> dict:
    return _set_active(user_id, False, request, admin)


@router.post("/{user_id}/enable")
def enable_user(user_id: int, request: Request, admin: User = Depends(require_admin)) -> dict:
    return _set_active(user_id, True, request, admin)


@router.delete("/{user_id}")
def delete_user(user_id: int, request: Request, admin: User = Depends(require_admin)) -> dict:
    """A real delete, only for a user with no history at all (created by mistake). Everybody else is deactivated:
    their chats, uploads and audit entries stay. The audit log keeps its rows (it has no link to the users table)."""
    target = target_user(user_id)
    if target.user_id == admin.user_id:
        raise HTTPException(status_code=400, detail="You cannot delete your own account.")
    _guard_last_admin(target, admin, new_role="USER", new_active=False, new_expires=None)
    history = _db(user_service.history, target)
    if any(history.values()):
        parts = [f"{n} {label}" for key, label in (("chats", "chat(s)"), ("uploads", "upload(s)"), ("grants", "permission record(s)"),
                                                   ("audit", "audit entr(ies)"), ("created_users", "user(s) created by them"))
                 if (n := history[key])]
        audit(request, admin, "USER_DELETED", "USER", user_id, False, {"employee_no": target.employee_no, "history": history})
        raise HTTPException(status_code=409, detail=f"{target.full_name} has history ({', '.join(parts)}) and cannot be deleted. "
                                                    "Deactivate the user instead: their data and the audit log stay.")
    _db(sessions.end_all, user_id)
    if not _db(user_service.delete, user_id):
        raise HTTPException(status_code=404, detail="User not found.")
    audit(request, admin, "USER_DELETED", "USER", user_id, True,
          {"employee_no": target.employee_no, "name": target.full_name, "role": target.role})
    return {"deleted": True}


@router.post("/{user_id}/unlock")
def unlock_user(user_id: int, request: Request, admin: User = Depends(require_admin)) -> dict:
    target_user(user_id)
    _db(user_service.unlock, user_id)
    audit(request, admin, "USER_UNLOCKED", "USER", user_id)
    return {"user": target_user(user_id).public()}


@router.post("/{user_id}/reset-password")
def reset_password(user_id: int, request: Request, body: ResetPasswordRequest | None = None,
                   admin: User = Depends(require_admin)) -> dict:
    """Sets a temporary password. The user must change it at the next login, and
    every session the user has now stops working."""
    _require_local_passwords()
    user = target_user(user_id)
    given = body.password if body else None
    password = given or passwords.generate_password()
    problem = passwords.check_rules(password, user.username)
    if problem:
        raise HTTPException(status_code=422, detail=problem)
    _db(user_service.set_password, user_id, passwords.hash_password(password), True)
    _db(sessions.end_all, user_id)
    audit(request, admin, "PASSWORD_RESET", "USER", user_id)
    result: dict = {"reset": True, "user": target_user(user_id).public()}
    if given is None:
        result["temporary_password"] = password
    return result
