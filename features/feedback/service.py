"""Feedback on answers (thumbs up / down) and its review by an administrator.

* Only the owner of a chat can rate its answers. One rating per answer; it can be changed or removed.
* At the first rating a snapshot is stored: question, answer, search question, sources (names, pages, chunk ids), model,
  answer language and the number check of the answer. So the review still works after the chat was archived or deleted.
* Feedback is kept FEEDBACK_KEEP_MONTHS months (longer than chats), then removed by the daily background job.
* "Add to test set" writes a candidate question to FEEDBACK_CANDIDATES_FILE (outside Git) for the golden set.
"""
from __future__ import annotations

import json
from datetime import datetime, timedelta
from pathlib import Path

from fastapi import HTTPException

from backend.core.config import settings
from backend.core.timeutil import iso, local_to_utc, local_today, utcnow
from backend.features.chat import language, translate
from backend.features.users.models import User
from backend.storage import storage

REASONS = ("wrong_answer", "incomplete", "wrong_source", "false_not_found", "language", "other")
STATUSES = ("open", "reviewed", "fixed")
COMMENT_MAX, NOTE_MAX = 500, 2000
WEEKS = 8

ANSWER_NOT_FOUND = "This answer was not found."
NOT_SET_UP = "Feedback is not set up on this server yet: run backend/sql/postgres/14_feedback.sql."


def call(function, *args, **kwargs):
    """A storage call; a database without the feedback table gives a clear message instead of a crash."""
    try:
        return function(*args, **kwargs)
    except HTTPException:
        raise
    except Exception as exc:
        missing = "answer_feedback" in str(exc) and "does not exist" in str(exc)
        raise HTTPException(status_code=503, detail=NOT_SET_UP if missing else f"Database error: {exc}")


def mine(row: dict) -> dict:
    """What the person who rated sees."""
    return {"rating": row["rating"], "reasons": row["reasons"] or [], "comment": row["comment"] or ""}


def for_chat(session_id: int, user_id: int) -> dict[int, dict]:
    """{message_id: the user's own rating} for a chat that is opened. Never stops the chat from opening."""
    try:
        return {int(r["message_id"]): mine(r) for r in storage().feedback.of_session(session_id, user_id)}
    except Exception as exc:
        print(f"[feedback] WARNING: the ratings of this chat could not be read: {exc}", flush=True)
        return {}


def rate(user: User, session_id: int, message_id: int, rating: str, reasons: list[str], comment: str) -> tuple[dict, str]:
    """Give or change a rating. Returns (the rating, "given" | "changed" | "same")."""
    store = storage().feedback
    answer = call(store.answer_of, user.user_id, session_id, message_id)
    if answer is None:                                  # also another user's chat: it looks like a missing one
        raise HTTPException(status_code=404, detail=ANSWER_NOT_FOUND)
    reasons = [r for r in REASONS if r in reasons] if rating == "down" else []
    comment = (comment.strip() or None) if rating == "down" else None
    now = utcnow()
    existing = call(store.get, message_id, user.user_id)
    if existing is None:
        call(store.add, {
            "message_id": message_id, "session_id": session_id, "user_id": user.user_id, "employee_no": user.username,
            "full_name": user.full_name, "department_id": user.department_id,
            "department": (call(storage().departments.get, user.department_id) or {}).get("name"),
            "rating": rating, "reasons": reasons, "comment": comment, "question": answer["question"],
            "answer": answer["answer"], "search_query": answer["search_query"], "sources": answer["sources"],
            "model": answer["model"], "answer_found": answer["answer_found"], "number_check": answer["number_check"],
            "answer_language": "urdu" if language.is_urdu(answer["answer"]) else "english",
            "created_at": now, "updated_at": now,
        })
        outcome = "given"
    elif (existing["rating"], existing["reasons"], existing["comment"]) == (rating, reasons, comment):
        outcome = "same"
    else:
        # a changed rating is looked at again; the admin's note stays
        call(store.change, existing["feedback_id"], {"rating": rating, "reasons": reasons, "comment": comment,
                                                     "status": "open", "updated_at": now})
        outcome = "changed"
    return {"rating": rating, "reasons": reasons, "comment": comment or ""}, outcome


def remove(user: User, session_id: int, message_id: int) -> bool:
    store = storage().feedback
    if call(store.answer_of, user.user_id, session_id, message_id) is None:
        raise HTTPException(status_code=404, detail=ANSWER_NOT_FOUND)
    return call(store.remove, message_id, user.user_id)


# ------------------------------------------------------------------------------------------------ the administrator

def _summary_row(row: dict) -> dict:
    return {"id": row["feedback_id"], "created_at": iso(row["created_at"]), "rating": row["rating"],
            "reasons": row["reasons"] or [], "comment": row["comment"] or "", "question": row["question"] or "",
            "documents": sorted({s.get("file_name") for s in row["sources"] or [] if s.get("file_name")}),
            "employee_no": row["employee_no"], "full_name": row["full_name"], "department": row["department"],
            "status": row["status"], "answer_found": row["answer_found"]}


def detail(row: dict) -> dict:
    return {**_summary_row(row), "answer": row["answer"] or "", "search_query": row["search_query"] or "",
            "sources": row["sources"] or [], "model": row["model"], "answer_language": row["answer_language"],
            "number_check": row["number_check"], "admin_note": row["admin_note"] or "", "reviewed_by": row["reviewed_by"],
            "reviewed_at": iso(row["reviewed_at"]), "exported_at": iso(row["exported_at"]),
            "message_id": row["message_id"], "session_id": row["session_id"], "updated_at": iso(row["updated_at"])}


def listing(page: int, page_size: int, **filters) -> tuple[list[dict], int]:
    rows, total = call(storage().feedback.page, page, page_size, rating="down", **filters)
    return [_summary_row(r) for r in rows], total


def documents() -> dict:
    rated, known = call(storage().feedback.documents)
    return {"rated": rated, "knowledge": known}


def one(feedback_id: int) -> dict:
    row = call(storage().feedback.get_by_id, feedback_id)
    if row is None:
        raise HTTPException(status_code=404, detail="Unknown feedback.")
    return row


def weekly() -> list[dict]:
    """Thumbs up / down of the last WEEKS weeks (Monday to Sunday, DISPLAY_TIMEZONE), the current week first."""
    today = local_today()
    monday = today - timedelta(days=today.weekday())
    starts = [monday - timedelta(weeks=n) for n in range(WEEKS)]
    since = local_to_utc(datetime.combine(starts[-1], datetime.min.time()))
    counts = {week: (up, down) for week, up, down in call(storage().feedback.weekly, since, settings.display_timezone)}
    return [{"week_start": w.isoformat(), "up": counts.get(w, (0, 0))[0], "down": counts.get(w, (0, 0))[1]} for w in starts]


def review(admin: User, feedback_id: int, status: str | None, note: str | None) -> dict:
    one(feedback_id)
    changes: dict = {"reviewed_by": admin.username, "reviewed_at": utcnow()}
    if status is not None:
        changes["status"] = status
    if note is not None:
        changes["admin_note"] = note.strip() or None
    call(storage().feedback.change, feedback_id, changes)
    return detail(one(feedback_id))


def _candidate(row: dict, document: str | None) -> dict:
    lang = {"urdu": "ur", "mixed": "mixed"}.get(translate.detect_language(row["question"] or ""), "en")
    return {"id": None, "question": row["question"], "lang": lang, "category": "feedback", "answerable": True,
            "expected": [{"doc": document}] if document else [], "answer_facts": [],
            "candidate": {"feedback_id": row["feedback_id"], "reasons": row["reasons"] or [], "comment": row["comment"] or "",
                          "answer": row["answer"], "search_query": row["search_query"], "exported_at": iso(utcnow())}}


def add_to_test_set(feedback_id: int, document: str | None) -> dict:
    """Write the question as a candidate line. Exporting the same feedback again replaces its line."""
    row = one(feedback_id)
    path = Path(settings.feedback_candidates_file)
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        kept = []
        if path.is_file():
            for line in path.read_text(encoding="utf-8").splitlines():
                try:
                    same = json.loads(line).get("candidate", {}).get("feedback_id") == feedback_id
                except (ValueError, AttributeError):
                    same = False                        # a line edited by hand stays as it is
                if line.strip() and not same:
                    kept.append(line)
        kept.append(json.dumps(_candidate(row, document), ensure_ascii=False))
        temporary = path.with_suffix(".tmp")
        temporary.write_text("\n".join(kept) + "\n", encoding="utf-8")
        temporary.replace(path)
    except OSError as exc:
        raise HTTPException(status_code=500, detail=f"The test-set file could not be written: {exc}")
    call(storage().feedback.change, feedback_id, {"exported_at": utcnow()})
    return {"file": str(path), "lines": len(kept)}


# ------------------------------------------------------------------------------------------------ retention

def purge_old() -> int:
    """Remove feedback older than FEEDBACK_KEEP_MONTHS (daily background job)."""
    before = utcnow() - timedelta(days=round(settings.feedback_keep_months * 30.44))
    try:
        return storage().feedback.purge(before)
    except Exception as exc:
        if "does not exist" in str(exc):                # sql 14 not run yet
            return 0
        raise
