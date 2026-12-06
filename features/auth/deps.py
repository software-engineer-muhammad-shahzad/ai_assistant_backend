"""FastAPI dependencies that protect routes.

    user  = Depends(get_current_user)            # any logged-in user (full login)
    admin = Depends(require_admin)               # ADMIN only
    user  = Depends(require_knowledge_manager)   # ADMIN, or USER with an active MANAGE_KNOWLEDGE grant

Everything is checked on EVERY request from the database: disabled or expired
accounts, a password change after the token was issued, and the temporary
permission window. So changes take effect at once.
"""
from __future__ import annotations

from datetime import timezone

from fastapi import Depends, HTTPException, Request

from backend.features.audit.service import audit
from backend.features.auth import sessions
from backend.features.auth.tokens import COOKIE_NAME, FULL, TokenData, read_token
from backend.features.permissions import service as permissions_service
from backend.features.users import service as user_service
from backend.features.users.models import User


def _session(request: Request) -> tuple[User, TokenData]:
    token = request.cookies.get(COOKIE_NAME)
    data = read_token(token) if token else None
    if data is None:
        raise HTTPException(status_code=401, detail="Not logged in.")
    try:
        user = user_service.get_by_id(data.user_id)
    except Exception as exc:
        raise HTTPException(status_code=503, detail=f"Database error: {exc}")
    if user is None or not user.is_active or user.is_expired:
        raise HTTPException(status_code=401, detail="Not logged in.")
    if data.session_id is None:
        raise HTTPException(status_code=401, detail="Not logged in.")      # a login from before sessions: log in again
    try:
        # a request counts as activity, except the browser's own background checks (X-Passive: 1)
        state = sessions.check(data.session_id, user.user_id, record=request.headers.get("x-passive") != "1")
    except Exception as exc:
        raise HTTPException(status_code=503, detail=f"Database error: {exc}")
    if state == "idle":
        audit(request, user, "LOGOUT_IDLE", "USER", user.user_id, True, {"by": "server"})
        raise HTTPException(status_code=401, detail="You were logged out because of inactivity.")
    if state != "ok":
        raise HTTPException(status_code=401, detail="Not logged in.")
    if user.password_changed_at is not None:
        changed = user.password_changed_at.replace(tzinfo=timezone.utc).timestamp()
        if data.issued_at < changed:
            raise HTTPException(status_code=401, detail="Your password was changed. Please log in again.")
    return user, data


def get_password_change_user(request: Request) -> User:
    """For POST /api/auth/change-password only: accepts the limited token too."""
    user, _ = _session(request)
    return user


def get_current_user(request: Request) -> User:
    user, data = _session(request)
    if data.scope != FULL or user.must_change_password:
        raise HTTPException(
            status_code=403,
            detail="Password change required. Only POST /api/auth/change-password is allowed.",
        )
    return user


def require_admin(user: User = Depends(get_current_user)) -> User:
    if not user.is_admin:
        raise HTTPException(status_code=403, detail="Administrator access required.")
    return user


def require_knowledge_manager(user: User = Depends(get_current_user)) -> User:
    try:
        allowed = permissions_service.can_manage_knowledge(user)
    except Exception as exc:
        raise HTTPException(status_code=503, detail=f"Database error: {exc}")
    if not allowed:
        raise HTTPException(
            status_code=403,
            detail="You need the MANAGE_KNOWLEDGE permission (ask an administrator).",
        )
    return user
