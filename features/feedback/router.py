"""/api/chats/{id}/messages/{id}/feedback (the owner of the chat) and /api/feedback (ADMIN only).

Every rating and every action of an administrator is written to the audit log. The audit row holds ids, the rating and
the reasons, never the text of a question, an answer or a comment."""
from __future__ import annotations

from datetime import datetime, timedelta
from typing import Literal

from fastapi import APIRouter, Depends, HTTPException, Query, Request
from pydantic import BaseModel, Field

from backend.core.http import Paging, page_of, paging
from backend.core.timeutil import to_utc_naive
from backend.features.audit.service import audit
from backend.features.auth.deps import get_current_user, require_admin
from backend.features.feedback import service
from backend.features.users.models import User

router = APIRouter(tags=["feedback"])

Reason = Literal["wrong_answer", "incomplete", "wrong_source", "false_not_found", "language", "other"]
Status = Literal["open", "reviewed", "fixed"]


class Rating(BaseModel):
    rating: Literal["up", "down"]
    reasons: list[Reason] = Field(default_factory=list, max_length=6)
    comment: str = Field(default="", max_length=service.COMMENT_MAX)


class Review(BaseModel):
    status: Status | None = None
    admin_note: str | None = Field(default=None, max_length=service.NOTE_MAX)


class TestSet(BaseModel):
    document: str | None = Field(default=None, max_length=500)


@router.put("/chats/{session_id}/messages/{message_id}/feedback")
def rate_answer(session_id: int, message_id: int, body: Rating, request: Request,
                user: User = Depends(get_current_user)) -> dict:
    saved, outcome = service.rate(user, session_id, message_id, body.rating, list(body.reasons), body.comment)
    if outcome != "same":
        audit(request, user, "FEEDBACK_GIVEN" if outcome == "given" else "FEEDBACK_CHANGED", "FEEDBACK", message_id, True,
              {"session_id": session_id, "message_id": message_id, "rating": saved["rating"], "reasons": saved["reasons"]})
    return saved


@router.delete("/chats/{session_id}/messages/{message_id}/feedback", status_code=204)
def remove_rating(session_id: int, message_id: int, request: Request, user: User = Depends(get_current_user)) -> None:
    if service.remove(user, session_id, message_id):
        audit(request, user, "FEEDBACK_REMOVED", "FEEDBACK", message_id, True,
              {"session_id": session_id, "message_id": message_id})


@router.get("/feedback/summary")
def summary(_: User = Depends(require_admin)) -> dict:
    return {"weeks": service.weekly()}


@router.get("/feedback/documents")
def documents(_: User = Depends(require_admin)) -> dict:
    return service.documents()


@router.get("/feedback")
def list_feedback(
    date_from: datetime | None = Query(None, description="UTC"),
    date_to: datetime | None = Query(None, description="UTC; a date alone includes that whole day"),
    reason: Reason | None = None,
    document: str | None = Query(None, max_length=500),
    department_id: int | None = None,
    status: Status | None = None,
    at: Paging = Depends(paging),
    _: User = Depends(require_admin),
) -> dict:
    """The thumbs-down feedback, newest first."""
    start, end = to_utc_naive(date_from), to_utc_naive(date_to)
    if end is not None and end == end.replace(hour=0, minute=0, second=0, microsecond=0):
        end += timedelta(days=1)
    items, total = service.listing(at.page, at.page_size, reason=reason, document=document or None,
                                   department_id=department_id, status=status, date_from=start, date_to=end)
    return page_of(items, total, at.page, at.page_size)


@router.get("/feedback/{feedback_id}")
def get_feedback(feedback_id: int, request: Request, admin: User = Depends(require_admin)) -> dict:
    row = service.one(feedback_id)
    audit(request, admin, "FEEDBACK_VIEWED", "FEEDBACK", feedback_id, True, {"message_id": row["message_id"]})
    return service.detail(row)


@router.patch("/feedback/{feedback_id}")
def review_feedback(feedback_id: int, body: Review, request: Request, admin: User = Depends(require_admin)) -> dict:
    if body.status is None and body.admin_note is None:
        raise HTTPException(status_code=422, detail="Give a status or a note.")
    saved = service.review(admin, feedback_id, body.status, body.admin_note)
    audit(request, admin, "FEEDBACK_REVIEWED", "FEEDBACK", feedback_id, True,
          {"status": saved["status"], "note_changed": body.admin_note is not None})
    return saved


@router.post("/feedback/{feedback_id}/test-set")
def add_to_test_set(feedback_id: int, body: TestSet, request: Request, admin: User = Depends(require_admin)) -> dict:
    result = service.add_to_test_set(feedback_id, body.document or None)
    audit(request, admin, "FEEDBACK_EXPORTED", "FEEDBACK", feedback_id, True, {"file_name": body.document})
    return result
