"""JWT creation and checking. The token travels in an httpOnly cookie.

scope "full"            : a normal login
scope "password_change" : the short login of a user who must change the password;
                          it works for POST /api/auth/change-password only.
"""
from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timedelta, timezone

import jwt

from backend.core.config import settings

ALGORITHM = "HS256"
COOKIE_NAME = "safety_session"
FULL = "full"
PASSWORD_CHANGE = "password_change"


@dataclass
class TokenData:
    user_id: int
    scope: str
    issued_at: float    # seconds since 1970 (UTC), with fractions
    session_id: str | None = None    # the login_sessions row of this login


def lifetime_seconds(scope: str) -> int:
    if scope == PASSWORD_CHANGE:
        return int(settings.limited_token_minutes * 60)
    return int(settings.token_hours * 3600)


def create_token(user_id: int, username: str, scope: str = FULL, session_id: str | None = None) -> str:
    now = datetime.now(timezone.utc)
    payload = {
        "sub": str(user_id),
        "username": username,
        "scope": scope,
        "sid": session_id,
        "iat": now,
        "ts": now.timestamp(),   # exact issue time (iat is whole seconds only)
        "exp": now + timedelta(seconds=lifetime_seconds(scope)),
    }
    return jwt.encode(payload, settings.jwt_secret, algorithm=ALGORITHM)


def read_token(token: str) -> TokenData | None:
    try:
        payload = jwt.decode(
            token, settings.jwt_secret, algorithms=[ALGORITHM],
            options={"require": ["exp", "sub", "iat", "ts"]},
        )
        scope = payload.get("scope", FULL)
        if scope not in (FULL, PASSWORD_CHANGE):
            return None
        return TokenData(int(payload["sub"]), scope, float(payload["ts"]), payload.get("sid"))
    except (jwt.PyJWTError, ValueError, TypeError):
        return None
