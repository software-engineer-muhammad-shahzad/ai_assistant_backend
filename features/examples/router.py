"""Example questions (mounted under /api/examples). The welcome screen asks for its questions (any signed-in user). Everything else is for
administrators: the pool per document, adding / editing / hiding / removing / replacing a question. Every change is written to the audit log."""
from __future__ import annotations

from fastapi import APIRouter, Depends, HTTPException, Request
from pydantic import BaseModel, Field

from backend.core.config import settings
from backend.core.timeutil import iso
from backend.features.audit.service import audit
from backend.features.auth.deps import get_current_user, require_admin
from backend.features.examples import service
from backend.features.users.models import User
from backend.storage import storage

router = APIRouter(prefix="/examples", tags=["examples"])


class NewQuestion(BaseModel):
    question: str = Field(min_length=1, max_length=2000)
    doc_id: int | None = None                  # None = a general question (not tied to one document)
    save_anyway: bool = False                  # save although the search could not confirm it (it is then marked "not verified")


class Change(BaseModel):
    question: str | None = Field(default=None, max_length=2000)
    active: bool | None = None
    save_anyway: bool = False


def _row(q: dict) -> dict:
    return {"id": q["id"], "question": q["question"], "source": q["source"], "active": q["active"], "verified": q["verified"],
            "score": q["score"], "created_at": iso(q["created_at"])}


def _details(q: dict, **extra) -> dict:
    return {"question": q["question"], "doc_id": q.get("doc_id"), "file_name": q.get("file_name"), "source": q.get("source"), **extra}


def _warning(verdict: dict) -> dict:
    return {"saved": False, "warning": f"This question is not verified: {verdict['reason']}. Save it anyway if you want it shown.",
            "reason": verdict["reason"], "score": verdict["score"]}


@router.get("/welcome")
def welcome(user: User = Depends(get_current_user)) -> dict:
    """Four questions from the pool for a new chat (any signed-in user; only knowledge-base documents and general questions are used)."""
    return {"questions": service.welcome()}


@router.get("")
def pool(user: User = Depends(require_admin)) -> dict:
    documents: dict = {}
    for r in storage().examples.pool():
        key = r["doc_id"]
        doc = documents.setdefault(key, {"doc_id": key, "file_name": r["file_name"] or "General", "general": key is None, "target": None, "questions": []})
        if r["question"] is not None:
            doc["questions"].append(_row(r["question"]))
    for doc in documents.values():
        info = storage().examples.document(doc["doc_id"]) if doc["doc_id"] is not None else None
        if info:
            doc["target"] = service.target_count(info["file_type"], info["page_count"], info["chars"])    # how many automatic questions it gets
    if None not in documents:
        documents[None] = {"doc_id": None, "file_name": "General", "general": True, "target": None, "questions": []}
    ordered = [d for k, d in documents.items() if k is not None] + [documents[None]]
    return {"enabled": settings.examples_enabled, "documents": ordered}


@router.post("")
def add(body: NewQuestion, request: Request, user: User = Depends(require_admin)) -> dict:
    """Add a question typed by an administrator. It is verified like an automatic one; when that fails nothing is saved and the answer
    is a warning, until the same request is repeated with save_anyway (the question is then saved as "not verified")."""
    try:
        text, doc_id, verdict = service.check_typed(body.question, body.doc_id)
    except service.QuestionError as exc:
        raise HTTPException(status_code=422, detail=str(exc))
    if not verdict["ok"] and not body.save_anyway:
        return _warning(verdict)
    new_id = storage().examples.add(doc_id, text, "manual", verdict["ok"], verdict["score"])
    saved = storage().examples.get(new_id)
    audit(request, user, "EXAMPLE_ADDED", "EXAMPLE_QUESTION", new_id, True, _details(saved, verified=verdict["ok"]))
    return {"saved": True, "verified": verdict["ok"], "question": _row(saved)}


@router.patch("/{question_id}")
def change(question_id: int, body: Change, request: Request, user: User = Depends(require_admin)) -> dict:
    """New wording (verified again, same warning rule) and / or hide (active false) / show (active true)."""
    old = storage().examples.get(question_id)
    if old is None:
        raise HTTPException(status_code=404, detail="Question not found.")
    if body.question is None and body.active is None:
        raise HTTPException(status_code=422, detail="Nothing to change.")
    fields: dict = {}
    verified = old["verified"]
    if body.question is not None and " ".join(body.question.split()) != old["question"]:
        try:
            text, _, verdict = service.check_typed(body.question, old["doc_id"])
        except service.QuestionError as exc:
            raise HTTPException(status_code=422, detail=str(exc))
        if not verdict["ok"] and not body.save_anyway:
            return _warning(verdict)
        fields.update(question=text, verified=verdict["ok"], score=verdict["score"])
        if old["source"] == "auto":
            fields["source"] = "manual"          # an edited automatic question is protected like a typed one: a rebuild never overwrites it
        verified = verdict["ok"]
    if body.active is not None and body.active != old["active"]:
        fields["active"] = body.active
    if fields:
        storage().examples.update(question_id, **fields)
        new = storage().examples.get(question_id)
        if "question" in fields:
            audit(request, user, "EXAMPLE_EDITED", "EXAMPLE_QUESTION", question_id, True, _details(new, before=old["question"], verified=verified))
        if "active" in fields:
            audit(request, user, "EXAMPLE_SHOWN" if fields["active"] else "EXAMPLE_HIDDEN", "EXAMPLE_QUESTION", question_id, True, _details(new))
    return {"saved": True, "verified": verified, "question": _row(storage().examples.get(question_id))}


@router.delete("/{question_id}")
def remove(question_id: int, request: Request, user: User = Depends(require_admin)) -> dict:
    """Remove a question. For a document's question it is remembered: an automatic rebuild never writes it again."""
    found = storage().examples.get(question_id)
    if found is None or not storage().examples.delete(question_id):
        raise HTTPException(status_code=404, detail="Question not found.")
    audit(request, user, "EXAMPLE_REMOVED", "EXAMPLE_QUESTION", question_id, True, _details(found))
    return {"deleted": True}


@router.post("/{question_id}/replace")
def replace(question_id: int, request: Request, user: User = Depends(require_admin)) -> dict:
    """Remove ONE automatic question and write one new verified question for the same document (different from all its questions and from
    everything removed from it before). When no good new question is found the question is just removed."""
    found = storage().examples.get(question_id)
    if found is None:
        raise HTTPException(status_code=404, detail="Question not found.")
    if found["source"] != "auto" or found["doc_id"] is None:
        raise HTTPException(status_code=422, detail="Only an automatic question of a document can be replaced.")
    new = service.replace_one(question_id)
    audit(request, user, "EXAMPLE_REPLACED", "EXAMPLE_QUESTION", question_id, new is not None,
          _details(found, new_question=None if new is None else new["question"]))
    if new is None:
        return {"replaced": False, "message": "No good new question could be found, so the question was only removed."}
    return {"replaced": True, "question": _row(new)}


@router.post("/build")
def build(user: User = Depends(require_admin)) -> dict:
    """Queue the writing for every READY document that has no automatic question yet (it runs in the background)."""
    if not settings.examples_enabled:
        raise HTTPException(status_code=409, detail="Example questions are switched off (EXAMPLES_ENABLED=false).")
    return {"queued": service.schedule_missing()}
