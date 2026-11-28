"""The User object (the people who log in)."""
from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime

from backend.core.timeutil import iso, utcnow

ROLES = ("ADMIN", "USER")


@dataclass
class User:
    user_id: int
    username: str                    # always equal to employee_no (the login name)
    first_name: str
    last_name: str
    employee_no: str
    department_id: int
    department_name: str | None
    designation: str
    role: str
    is_active: bool
    must_change_password: bool
    password_changed_at: datetime | None = None
    failed_attempts: int = 0
    locked_until: datetime | None = None
    account_expires_at: datetime | None = None
    created_by: int | None = None
    created_at: datetime | None = None
    updated_at: datetime | None = None
    last_login_at: datetime | None = None
    notes: str | None = None

    @property
    def is_admin(self) -> bool:
        return self.role == "ADMIN"

    @property
    def full_name(self) -> str:
        return f"{self.first_name} {self.last_name}".strip()

    @property
    def is_expired(self) -> bool:
        return bool(self.account_expires_at and self.account_expires_at <= utcnow())

    @property
    def is_locked(self) -> bool:
        return bool(self.locked_until and self.locked_until > utcnow())

    @property
    def status(self) -> str:
        if not self.is_active:
            return "disabled"
        if self.is_expired:
            return "expired"
        if self.is_locked:
            return "locked"
        return "active"

    def public(self) -> dict:
        """What the API may show. Never includes the password hash."""
        return {
            "user_id": self.user_id,
            "username": self.username,
            "employee_no": self.employee_no,
            "first_name": self.first_name,
            "last_name": self.last_name,
            "full_name": self.full_name,
            "department_id": self.department_id,
            "department": self.department_name,
            "designation": self.designation,
            "role": self.role,
            "is_active": self.is_active,
            "status": self.status,
            "must_change_password": self.must_change_password,
            "password_changed_at": iso(self.password_changed_at),
            "locked_until": iso(self.locked_until),
            "account_expires_at": iso(self.account_expires_at),
            "created_by": self.created_by,
            "created_at": iso(self.created_at),
            "updated_at": iso(self.updated_at),
            "last_login_at": iso(self.last_login_at),
            "notes": self.notes,
        }
