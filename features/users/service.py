"""Users: reading and writing. No SQL here: the database work is done by the storage layer
(backend/storage/, see storage().users).

All timestamps are naive UTC.
"""
from __future__ import annotations

import re
from datetime import datetime, timedelta

from backend.core.timeutil import utcnow
from backend.features.users.models import User
from backend.storage import storage
from backend.storage.errors import DuplicateUser  # noqa: F401  (used by the routers)

# the employee number is also the login name
EMPLOYEE_NO_RE = re.compile(r"^[a-z0-9][a-z0-9._@-]{2,49}$")

MAX_FAILED_ATTEMPTS = 5
LOCK_MINUTES = 15

EDITABLE_FIELDS = {
    "first_name", "last_name", "department_id", "designation", "role", "is_active",
    "account_expires_at", "notes",
}


def normalize_username(value: str) -> str:
    return value.strip().lower()


def _to_user(record: dict) -> tuple[User, str]:
    data = {k: v for k, v in record.items()
            if k in User.__dataclass_fields__}      # drops password_hash and the list-only counters
    return User(**data), record["password_hash"]


def get_by_id(user_id: int) -> User | None:
    record = storage().users.find_by_id(user_id)
    return _to_user(record)[0] if record else None


def get_with_hash(username: str) -> tuple[User, str] | None:
    record = storage().users.find_by_username(normalize_username(username))
    return _to_user(record) if record else None


def list_users(
    search: str | None = None,
    department_id: int | None = None,
    role: str | None = None,
    status: str | None = None,
    page: int = 1,
    page_size: int = 25,
) -> tuple[list[dict], int]:
    """One page of users with last login, question/upload counts and the active permission."""
    records, total = storage().users.list_page(search, department_id, role, status, utcnow(), page, page_size)
    items = []
    for record in records:
        user, _ = _to_user(record)
        item = user.public()
        item["question_count"] = record["question_count"]
        item["upload_count"] = record["upload_count"]
        grant_until = record["knowledge_permission_until"]
        item["knowledge_permission_until"] = grant_until.isoformat() + "Z" if grant_until else None
        items.append(item)
    return items, total


def history(user: User) -> dict:
    """What ties the user to other data (chats, uploads, permissions, audit entries, users created by them)."""
    return storage().users.history(user.user_id, user.username)


def delete(user_id: int) -> bool:
    return storage().users.delete(user_id)


def counts(user: User) -> dict:
    """Question / upload counts for one user."""
    questions, uploads = storage().users.counts(user.user_id, user.username)
    return {"question_count": questions, "upload_count": uploads}


def create_user(
    employee_no: str, first_name: str, last_name: str, department_id: int, designation: str,
    password_hash: str, role: str = "USER", must_change_password: bool = True,
    account_expires_at: datetime | None = None, notes: str | None = None,
    created_by: int | None = None,
) -> User:
    employee_no = normalize_username(employee_no)
    new_id = storage().users.insert(
        {"employee_no": employee_no, "first_name": first_name, "last_name": last_name,
         "department_id": department_id, "designation": designation, "password_hash": password_hash,
         "role": role, "must_change_password": must_change_password,
         "account_expires_at": account_expires_at, "created_by": created_by, "notes": notes},
        utcnow(),
    )
    return get_by_id(new_id)


def update_user(user_id: int, **fields) -> User | None:
    for name in fields:
        if name not in EDITABLE_FIELDS:
            raise ValueError(f"cannot update {name}")
    if fields:
        storage().users.update(user_id, fields, utcnow())
    return get_by_id(user_id)


def set_password(user_id: int, password_hash: str, must_change: bool) -> None:
    """New password. Sessions issued before now stop working (password_changed_at),
    and any lock / failed attempts are cleared."""
    storage().users.set_password(user_id, password_hash, must_change, utcnow())


def unlock(user_id: int) -> None:
    storage().users.unlock(user_id, utcnow())


def record_failure(user_id: int) -> datetime | None:
    """Count a failed login. The 5th failure locks the account for 15 minutes.
    Returns the lock end time when the account is now locked."""
    until = utcnow() + timedelta(minutes=LOCK_MINUTES)
    storage().users.record_failure(user_id, MAX_FAILED_ATTEMPTS, until)
    user = get_by_id(user_id)
    return user.locked_until if user and user.is_locked else None


def record_success(user_id: int) -> None:
    storage().users.record_success(user_id, utcnow())


def replace_hash(user_id: int, password_hash: str) -> None:
    """Store a stronger hash after a successful login (sessions stay valid)."""
    storage().users.replace_hash(user_id, password_hash)


def count_other_active_admins(exclude_user_id: int) -> int:
    return storage().users.count_other_active_admins(exclude_user_id, utcnow())
