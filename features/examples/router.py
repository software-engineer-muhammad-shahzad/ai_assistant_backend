"""Example questions (mounted under /api/examples): the welcome screen asks for its questions; the knowledge managers see the pool
per document, remove a question (written to the audit log) and queue the writing for documents that have none."""
from __future__ import annotations

from fastapi import APIRouter, Depends, HTTPException, Request

from backend.core.config import settings
from backend.core.http import db_call
from backend.core.timeutil import iso
from backend.features.audit.service import audit
from backend.features.auth.deps import get_current_user, require_knowledge_manager
from backend.features.examples import service
from backend.features.users.models import User
from backend.storage import storage

router = APIRouter(prefix="/examples", tags=["examples"])


@router.get("/welcome")
def welcome(user: User = Depends(get_current_user)) -> dict:
    """Four questions from the pool for a new chat (any signed-in user; only knowledge-base documents are ever used)."""
    return {"questions": service.welcome()}


@router.get("")
def pool(user: User = Depends(require_knowledge_manager)) -> dict:
    rows = storage().examples.pool()
    documents: dict[int, dict] = {}
    for r in rows:
        doc = documents.setdefault(r["doc_id"], {"doc_id": r["doc_id"], "file_name": r["file_name"], "questions": []})
        if r["id"] is not None:
            doc["questions"].append({"id": r["id"], "question": r["question"], "score": r["score"], "active": r["active"],
                                     "created_at": iso(r["created_at"])})
    return {"enabled": settings.examples_enabled, "documents": list(documents.values())}


@router.delete("/{question_id}")
def remove(question_id: int, request: Request, user: User = Depends(require_knowledge_manager)) -> dict:
    found = storage().examples.get(question_id)
    if found is None or not storage().examples.delete(question_id):
        raise HTTPException(status_code=404, detail="Question not found.")
    audit(request, user, "EXAMPLE_REMOVED", "EXAMPLE_QUESTION", question_id, True,
          {"question": found["question"], "doc_id": found["doc_id"], "file_name": found["file_name"]})
    return {"deleted": True}


@router.post("/build")
def build(user: User = Depends(require_knowledge_manager)) -> dict:
    """Queue the writing for every READY document that has no question yet (it runs in the background)."""
    if not settings.examples_enabled:
        raise HTTPException(status_code=409, detail="Example questions are switched off (EXAMPLES_ENABLED=false).")
    return {"queued": service.schedule_missing()}
