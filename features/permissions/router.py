"""/api/users/{id}/permissions and /api/permissions/{id}/revoke - temporary permission MANAGE_KNOWLEDGE
(ADMIN only)."""
from __future__ import annotations

from datetime import datetime, timedelta

from fastapi import APIRouter, Depends, HTTPException, Request
from pydantic import BaseModel, Field

from backend.core.config import settings
from backend.core.http import Paging, db_call, page_of, paging
from backend.core.timeutil import to_utc_naive, utcnow
from backend.features.audit.service import audit
from backend.features.auth.deps import require_admin
from backend.features.permissions import service as permissions_service
from backend.features.users.lookup import target_user
from backend.features.users.models import User

router = APIRouter(tags=["permissions"])


class GrantRequest(BaseModel):
    valid_from: datetime | None = Field(default=None, description="UTC. Default: now")
    valid_until: datetime = Field(description="UTC. At most MAX_GRANT_DAYS after valid_from")
    reason: str | None = Field(default=None, max_length=500)



@router.get("/users/{user_id}/permissions")
def list_permissions(user_id: int, at: Paging = Depends(paging), _: User = Depends(require_admin)) -> dict:
    """The user's grants, newest first."""
    target_user(user_id)
    items, total = db_call(permissions_service.list_grants, user_id, at.page, at.page_size)
    return page_of(items, total, at.page, at.page_size)


@router.post("/users/{user_id}/permissions", status_code=201)
def grant_permission(user_id: int, body: GrantRequest, request: Request,
                     admin: User = Depends(require_admin)) -> dict:
    """Give MANAGE_KNOWLEDGE for a limited time (times in UTC)."""
    target = target_user(user_id)
    if target.is_admin:
        raise HTTPException(status_code=400, detail="Administrators always have this permission.")
    if not target.is_active:
        raise HTTPException(status_code=400, detail="The user is disabled.")
    now = utcnow()
    valid_from = to_utc_naive(body.valid_from) or now
    valid_until = to_utc_naive(body.valid_until)
    if valid_until <= valid_from:
        raise HTTPException(status_code=422, detail="valid_until must be after valid_from.")
    if valid_until <= now:
        raise HTTPException(status_code=422, detail="valid_until must be in the future.")
    if valid_until > valid_from + timedelta(days=settings.max_grant_days):
        raise HTTPException(
            status_code=422,
            detail=f"A grant can last at most {settings.max_grant_days} days (MAX_GRANT_DAYS).",
        )
    reason = (body.reason or "").strip() or None
    grant = db_call(permissions_service.create_grant, user_id, admin.user_id, valid_from, valid_until, reason)
    audit(request, admin, "PERMISSION_GRANTED", "PERMISSION", grant["grant_id"], True,
          {"user_id": user_id, "username": target.username, "permission": grant["permission"],
           "valid_from": grant["valid_from"], "valid_until": grant["valid_until"], "reason": reason})
    return {"grant": grant}


@router.post("/permissions/{grant_id}/revoke")
def revoke_permission(grant_id: int, request: Request, admin: User = Depends(require_admin)) -> dict:
    grant = db_call(permissions_service.get_grant, grant_id)
    if grant is None:
        raise HTTPException(status_code=404, detail="Grant not found.")
    if grant["state"] in ("revoked", "expired"):
        raise HTTPException(status_code=409, detail=f"This grant is already {grant['state']}.")
    db_call(permissions_service.revoke_grant, grant_id, admin.user_id)
    audit(request, admin, "PERMISSION_REVOKED", "PERMISSION", grant_id, True,
          {"user_id": grant["user_id"], "permission": grant["permission"]})
    return {"grant": db_call(permissions_service.get_grant, grant_id)}
