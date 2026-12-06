"""Login sessions: the server-side idle limit.

Every login has a row in login_sessions (storage().sessions) with its last activity. A request after IDLE_TIMEOUT_MINUTES
of silence is answered with 401, and the session is ended. This cannot be bypassed by a sleeping laptop, a closed tab
or a browser that restores its cookies at start-up. TOKEN_HOURS stays the absolute maximum (the token expires).
The browser logs out a little BEFORE this limit (IDLE_GRACE_SECONDS earlier), so the screen and the server agree.
"""
from __future__ import annotations

import secrets
from datetime import timedelta

from backend.core.config import settings
from backend.core.timeutil import utcnow
from backend.storage import storage

# the server waits this long after the browser's own idle limit (the browser logs out first, with its warning)
IDLE_GRACE_SECONDS = 15
# the warning dialog before an idle logout
WARNING_SECONDS = 60


def idle_seconds() -> int:
    """The idle limit in seconds (0 = no limit)."""
    return int(round(settings.idle_timeout_minutes * 60))


def warning_seconds() -> int:
    """How long before the logout the browser warns: 60 seconds (half of the limit when that is shorter)."""
    limit = idle_seconds()
    return 0 if limit <= 0 else min(WARNING_SECONDS, max(1, limit // 2))


def start(user_id: int) -> str:
    session_id = secrets.token_urlsafe(32)
    storage().sessions.create(session_id, user_id, utcnow())
    return session_id


def check(session_id: str, user_id: int, record: bool = True) -> str:
    """"ok", "missing" or "idle" (see SessionStore.touch). `record`: this request counts as activity."""
    now = utcnow()
    limit = idle_seconds()
    cutoff = now - timedelta(seconds=limit + IDLE_GRACE_SECONDS) if limit > 0 else None
    return storage().sessions.touch(session_id, user_id, now, cutoff, record)


def end(session_id: str) -> bool:
    return storage().sessions.end(session_id)


def end_all(user_id: int) -> int:
    return storage().sessions.end_for_user(user_id)
