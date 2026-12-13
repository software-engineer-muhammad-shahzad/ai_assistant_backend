"""Audit log.

    audit(request, user, "DOC_UPLOAD", "DOCUMENT", doc_id, True, {"file_name": "a.pdf"})

Never breaks the action it records: if the row cannot be written the error is
logged and the program goes on. Nothing in the API edits audit rows. Old rows are removed only by the
administrator's archive flow (features/archives): never automatically.
Never put passwords or tokens in `details`. Times are UTC.
No SQL here: the rows are written and read by storage().audit (backend/storage/).
"""
from __future__ import annotations

import json
import logging
from typing import Iterator

from fastapi import Request

from backend.features.users.models import User

from backend.core.config import settings
from backend.core.timeutil import iso, utcnow
from backend.features.chat import history as chat_history
from backend.storage import storage

log = logging.getLogger("audit")

ACTIONS = (
    "LOGIN", "LOGIN_FAILED", "ACCOUNT_LOCKED", "LOGOUT", "LOGOUT_IDLE", "PASSWORD_CHANGED", "PASSWORD_RESET",
    "CHAT_QUESTION", "DOC_UPLOAD", "DOC_REPLACE", "DOC_DELETE", "DOC_REINDEX",
    "USER_CREATED", "USER_DELETED", "USER_UPDATED", "ROLE_CHANGED", "USER_DISABLED", "USER_ENABLED", "USER_UNLOCKED",
    "PERMISSION_GRANTED", "PERMISSION_REVOKED", "PERMISSION_EXPIRED",
    "SPEECH_TRANSCRIBE", "STORAGE_WARNING",
    "ARCHIVE_CREATED", "ARCHIVE_VERIFIED", "ARCHIVE_FAILED", "ARCHIVE_DELETED",
    "EXAMPLE_ADDED", "EXAMPLE_EDITED", "EXAMPLE_HIDDEN", "EXAMPLE_SHOWN", "EXAMPLE_REMOVED", "EXAMPLE_REPLACED",
    "FEEDBACK_GIVEN", "FEEDBACK_CHANGED", "FEEDBACK_REMOVED", "FEEDBACK_VIEWED", "FEEDBACK_REVIEWED", "FEEDBACK_EXPORTED",
)


def client_info(request: Request | None) -> tuple[str | None, str | None]:
    if request is None:
        return None, None
    ip = request.client.host if request.client else None
    if settings.trust_proxy_headers:
        forwarded = request.headers.get("x-forwarded-for", "")
        if forwarded.strip():
            ip = forwarded.split(",")[0].strip()
    agent = request.headers.get("user-agent")
    return (ip[:64] if ip else None), (agent[:400] if agent else None)


def audit(
    request: Request | None,
    user: User | None,
    action: str,
    target_type: str | None = None,
    target_id: int | str | None = None,
    success: bool = True,
    details: dict | None = None,
    *,
    actor_id: int | None = None,
    actor_name: str | None = None,
    actor_role: str | None = None,
) -> None:
    """Write one audit row. Pass `user` (the person acting) or, when there is no
    logged-in user (failed login, background job), actor_id / actor_name / actor_role."""
    try:
        ip, agent = client_info(request)
        if user is not None:
            actor_id, actor_name, actor_role = user.user_id, user.username, user.role
        text = json.dumps(details, ensure_ascii=False, default=str) if details else None
        storage().audit.write({
            "event_time": utcnow(), "user_id": actor_id,
            "username": (actor_name or None) and actor_name[:100],
            "user_role": actor_role, "action": action[:50], "target_type": target_type,
            "target_id": None if target_id is None else str(target_id)[:100],
            "success": success, "details": text, "ip_address": ip, "user_agent": agent,
        })
    except Exception as exc:  # never break the main action
        log.error("could not write audit row %s: %s", action, exc)
        print(f"[audit] could not write {action}: {exc}", flush=True)


# --------------------------------------------------------------------- reading

def _row(data: dict) -> dict:
    """A stored row as the API shows it (times as text, details as JSON)."""
    data = dict(data)
    data["event_time"] = iso(data["event_time"])
    raw = data["details"]
    try:
        data["details"] = raw if isinstance(raw, (dict, list)) else (json.loads(raw) if raw else None)
    except ValueError:
        data["details"] = raw
    return data


parse_row = _row     # for the archive: the same shape as the API


def add_question_texts(rows: list[dict]) -> list[dict]:
    """A CHAT_QUESTION row only refers to the saved question (session_id, message_id). Put the question text into
    `details.question` for display: it is read from the chat history, or from the archive of an old month.
    A row without a text (the chat was removed) simply has no `question`."""
    wanted = [r["details"]["message_id"] for r in rows
              if r["action"] == "CHAT_QUESTION" and isinstance(r["details"], dict)
              and isinstance(r["details"].get("message_id"), int) and "question" not in r["details"]]
    if wanted:
        try:
            texts = chat_history.lookup_questions(wanted)
        except Exception as exc:              # showing the log must not depend on the archive being readable
            log.error("could not look up the question texts: %s", exc)
            texts = {}
        for r in rows:
            d = r["details"]
            if r["action"] == "CHAT_QUESTION" and isinstance(d, dict) and d.get("message_id") in texts:
                d["question"] = texts[d["message_id"]]
    return rows


def query(page: int, page_size: int, **filters) -> tuple[list[dict], int]:
    rows, total = storage().audit.query(page, page_size, filters)
    return add_question_texts([_row(r) for r in rows]), total


def iter_all(batch: int = 1000, **filters) -> Iterator[dict]:
    """Every matching row, newest first (for the CSV export)."""
    group: list[dict] = []
    for row in storage().audit.iter_all(batch, filters):
        group.append(_row(row))
        if len(group) >= batch:
            yield from add_question_texts(group)
            group = []
    yield from add_question_texts(group)
