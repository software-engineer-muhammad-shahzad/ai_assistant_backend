"""Temporary permission MANAGE_KNOWLEDGE (knowledge base upload / replace / re-index / delete).

A grant counts only when valid_from <= now < valid_until and it is not revoked.
It is checked on every request. ADMIN always has the permission.
All times are naive UTC. No SQL here: see storage().permissions (backend/storage/).
"""
from __future__ import annotations

from datetime import datetime, timedelta

from backend.features.users.models import User

from backend.core.config import settings
from backend.core.timeutil import iso, utcnow
from backend.features.audit.service import audit
from backend.storage import storage

MANAGE_KNOWLEDGE = "MANAGE_KNOWLEDGE"


def _grant(data: dict) -> dict:
    now = utcnow()
    if data["revoked_at"]:
        state = "revoked"
    elif data["valid_until"] <= now:
        state = "expired"
    elif data["valid_from"] > now:
        state = "upcoming"
    else:
        state = "active"
    return {
        "grant_id": data["grant_id"], "user_id": data["user_id"], "permission": data["permission"],
        "granted_by": data["granted_by"], "granted_by_name": data.get("granted_by_name"),
        "granted_at": iso(data["granted_at"]), "valid_from": iso(data["valid_from"]),
        "valid_until": iso(data["valid_until"]), "reason": data["reason"],
        "revoked_at": iso(data["revoked_at"]), "revoked_by": data["revoked_by"], "state": state,
    }


def active_grant(user_id: int) -> dict | None:
    """The grant that is valid right now (the one ending last), or None."""
    data = storage().permissions.active(user_id, MANAGE_KNOWLEDGE, utcnow())
    return _grant(data) if data else None


def can_manage_knowledge(user: User) -> bool:
    return user.is_admin or active_grant(user.user_id) is not None


def list_grants(user_id: int, page: int = 1, page_size: int = 20) -> tuple[list[dict], int]:
    items, total = storage().permissions.list_for_user_page(user_id, page, page_size)
    return [_grant(g) for g in items], total


def get_grant(grant_id: int) -> dict | None:
    data = storage().permissions.get(grant_id)
    return _grant(data) if data else None


def create_grant(user_id: int, granted_by: int, valid_from: datetime, valid_until: datetime,
                 reason: str | None) -> dict:
    new_id = storage().permissions.insert(user_id, MANAGE_KNOWLEDGE, granted_by, utcnow(),
                                          valid_from, valid_until, reason)
    return get_grant(new_id)


def revoke_grant(grant_id: int, revoked_by: int) -> None:
    storage().permissions.revoke(grant_id, revoked_by, utcnow())


def expired_unlogged(since: datetime) -> list[tuple]:
    """Grants that ended (not revoked) after `since` and have no PERMISSION_EXPIRED audit row yet."""
    return storage().permissions.expired_unlogged(utcnow(), since)


EXPIRY_LOOKBACK_DAYS = 365      # grants that ended longer ago than this are not logged any more


def log_expired_grants() -> int:
    """Daily job step: write PERMISSION_EXPIRED to the audit log, once for each grant that ended."""
    since = utcnow() - timedelta(days=EXPIRY_LOOKBACK_DAYS)
    rows = expired_unlogged(since)
    for grant_id, user_id, username, role, valid_until in rows:
        audit(None, None, "PERMISSION_EXPIRED", "PERMISSION", grant_id, True,
              {"user_id": user_id, "valid_until": valid_until.isoformat() + "Z"},
              actor_id=user_id, actor_name=username, actor_role=role)
    return len(rows)
