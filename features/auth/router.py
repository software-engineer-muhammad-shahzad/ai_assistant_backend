"""/api/auth - login, logout, who am I, change password."""
from __future__ import annotations

from fastapi import APIRouter, Depends, HTTPException, Request, Response
from pydantic import BaseModel, Field

from backend.core.config import settings
from backend.features.audit.service import audit
from backend.features.auth import passwords, sessions
from backend.features.auth.deps import get_current_user, get_password_change_user
from backend.features.auth.errors import AuthError
from backend.features.auth.provider import get_provider
from backend.features.auth.tokens import COOKIE_NAME, FULL, PASSWORD_CHANGE, create_token, read_token
from backend.features.permissions import service as permissions_service
from backend.features.speech.router import availability as speech_availability
from backend.features.users import service as user_service
from backend.features.users.models import User

router = APIRouter(prefix="/auth", tags=["auth"])


class LoginRequest(BaseModel):
    # the employee number
    username: str = Field(min_length=1, max_length=100)
    password: str = Field(min_length=1, max_length=256)


class ChangePasswordRequest(BaseModel):
    current_password: str = Field(min_length=1, max_length=256)
    new_password: str = Field(min_length=1, max_length=256)


def _cookie_options() -> dict:
    return {"httponly": True, "samesite": "lax", "secure": settings.cookie_secure, "path": "/"}


# The login cookie is a SESSION cookie: no Max-Age and no Expires, so the browser forgets it when it is closed (a page
# refresh keeps it). The token inside still ends after TOKEN_HOURS, and the server ends an idle session (sessions.py).


@router.post("/login")
def login(body: LoginRequest, request: Request, response: Response) -> dict:
    try:
        user = get_provider().authenticate(body.username, body.password)
    except AuthError as exc:
        audit(request, None, "LOGIN_FAILED", "USER", exc.user_id, False, {"reason": exc.code},
              actor_id=exc.user_id, actor_name=exc.username or user_service.normalize_username(body.username))
        if exc.code == "locked_now":
            audit(request, None, "ACCOUNT_LOCKED", "USER", exc.user_id, True,
                  {"minutes": user_service.LOCK_MINUTES}, actor_id=exc.user_id, actor_name=exc.username)
        raise HTTPException(status_code=exc.status, detail=exc.message)
    except Exception as exc:
        raise HTTPException(status_code=503, detail=f"Login is not available: {exc}")

    scope = PASSWORD_CHANGE if user.must_change_password else FULL
    audit(request, user, "LOGIN", "USER", user.user_id, True,
          {"password_change_required": user.must_change_password})
    try:
        session_id = sessions.start(user.user_id)
    except Exception as exc:
        raise HTTPException(status_code=503, detail=f"Login is not available: {exc}")
    response.set_cookie(COOKIE_NAME, create_token(user.user_id, user.username, scope, session_id), **_cookie_options())
    if user.must_change_password:
        return {
            "password_change_required": True,
            "message": "You must change your password. Call POST /api/auth/change-password, then log in again.",
            "user": {"username": user.username, "full_name": user.full_name},
        }
    return {"password_change_required": False, "user": user.public()}


@router.post("/logout")
def logout(request: Request, response: Response, reason: str | None = None) -> dict:
    """reason=idle: the browser logs the person out after the idle warning (recorded as LOGOUT_IDLE)."""
    token = request.cookies.get(COOKIE_NAME)
    data = read_token(token) if token else None
    if data is not None:
        try:
            user = user_service.get_by_id(data.user_id)
            existed = sessions.end(data.session_id) if data.session_id else False
        except Exception:
            user, existed = None, False
        if user is not None:
            if reason == "idle":
                if existed:     # when the server ended the session first, it recorded LOGOUT_IDLE already
                    audit(request, user, "LOGOUT_IDLE", "USER", user.user_id, True, {"by": "browser"})
            else:
                audit(request, user, "LOGOUT", "USER", user.user_id)
    response.delete_cookie(COOKIE_NAME, **_cookie_options())
    return {"logged_out": True}


@router.get("/me")
def me(user: User = Depends(get_current_user)) -> dict:
    grant = None if user.is_admin else permissions_service.active_grant(user.user_id)
    return {
        "user": user.public(),
        "can_manage_knowledge": user.is_admin or grant is not None,
        # which speech features the browser may show (mic / speaker buttons)
        "speech": speech_availability(),
        # the idle logout: the browser warns `idle_warning_seconds` before `idle_timeout_seconds` of silence (0 = never)
        "idle_timeout_seconds": sessions.idle_seconds(),
        "idle_warning_seconds": sessions.warning_seconds(),
        # A temporary grant, with the end date (admins always have the permission)
        "knowledge_grant": (
            {"grant_id": grant["grant_id"], "valid_from": grant["valid_from"],
             "valid_until": grant["valid_until"]} if grant else None
        ),
    }


@router.post("/activity")
def activity(_: User = Depends(get_current_user)) -> dict:
    """The browser says the person is active (or an answer is being written). Like any request, it keeps the session alive."""
    return {"ok": True}


@router.post("/change-password")
def change_password(body: ChangePasswordRequest, request: Request, response: Response,
                    user: User = Depends(get_password_change_user)) -> dict:
    """Allowed for every logged-in user, also with the limited 'password change required' login.
    The session ends afterwards: log in again with the new password."""
    if not get_provider().supports_password_change:
        raise HTTPException(status_code=400, detail="Passwords are managed outside this application.")

    def fail(status: int, message: str, reason: str):
        audit(request, user, "PASSWORD_CHANGED", "USER", user.user_id, False, {"reason": reason})
        raise HTTPException(status_code=status, detail=message)

    found = user_service.get_with_hash(user.username)
    if found is None or not passwords.verify_password(found[1], body.current_password):
        user_service.record_failure(user.user_id)  # a stolen session cannot guess the old password freely
        fail(400, "The current password is wrong.", "wrong_current_password")
    if body.new_password == body.current_password:
        fail(422, "The new password must be different from the current one.", "same_password")
    problem = passwords.check_rules(body.new_password, user.username)
    if problem:
        fail(422, problem, "weak_password")

    user_service.set_password(user.user_id, passwords.hash_password(body.new_password), must_change=False)
    audit(request, user, "PASSWORD_CHANGED", "USER", user.user_id, True)
    sessions.end_all(user.user_id)
    response.delete_cookie(COOKIE_NAME, **_cookie_options())
    return {"changed": True, "login_required": True,
            "message": "Password changed. Please log in again with the new password."}
