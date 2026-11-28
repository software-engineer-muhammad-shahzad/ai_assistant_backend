"""/api/chats - the logged-in user's saved chats (never anybody else's)."""
from __future__ import annotations

from fastapi import APIRouter, Depends, HTTPException, Query, Request
from pydantic import BaseModel, Field, field_validator

from backend.core.http import db_call, page_of
from backend.features.auth.deps import get_current_user
from backend.core.timeutil import iso, utcnow
from backend.features.chat import attachments, history
from backend.features.chat import sources as source_selection
from backend.storage import storage
from backend.features.users.models import User

router = APIRouter(tags=["chats"])


class RenameRequest(BaseModel):
    title: str = Field(max_length=200)

    @field_validator("title")
    @classmethod
    def not_blank(cls, value: str) -> str:
        value = " ".join(value.split())
        if not value:
            raise ValueError("The title must not be empty.")
        return value


@router.get("/chats")
def list_chats(page: int = Query(1, ge=1), page_size: int = Query(30, ge=1, le=100),
               user: User = Depends(get_current_user)) -> dict:
    items, total = db_call(history.list_chats, user.user_id, page, page_size)
    return page_of(items, total, page, page_size)


@router.get("/chats/{session_id}")
def get_chat(session_id: int, user: User = Depends(get_current_user)) -> dict:
    return db_call(history.get_chat, user.user_id, session_id, user.username)


@router.patch("/chats/{session_id}")
def rename_chat(session_id: int, body: RenameRequest, user: User = Depends(get_current_user)) -> dict:
    return db_call(history.rename_chat, user.user_id, session_id, body.title)


class AttachRequest(BaseModel):
    file_name: str = Field(min_length=1, max_length=500)


@router.put("/chats/{session_id}/attachment")
def attach_file(session_id: int, body: AttachRequest, user: User = Depends(get_current_user)) -> dict:
    """Attach one of the user's own uploads to this chat (the latest attached file is the chat's document)."""
    db_call(history.attach, user.user_id, user.username, session_id, body.file_name)
    return {"attached": history.attachment_state(user.username, body.file_name)}


@router.delete("/chats/{session_id}/attachment", status_code=204)
def detach_file(session_id: int, user: User = Depends(get_current_user)) -> None:
    """Remove the attached file from the chat (the upload itself stays in My Uploads)."""
    db_call(history.attach, user.user_id, user.username, session_id, None)


@router.put("/chats/{session_id}/sources")
def save_sources(session_id: int, body: source_selection.SourcesBody, user: User = Depends(get_current_user)) -> dict:
    """Save the "Search in" selection of a chat (so it is restored when the chat is reopened)."""
    def save():
        selection = source_selection.check_selection(user.username, body.model_dump())
        if not storage().chats.set_search_in(user.user_id, session_id, selection):
            raise HTTPException(status_code=404, detail=history.NOT_FOUND)
        return selection
    return {"sources": db_call(save)}


@router.get("/chat/sources/knowledge")
def selectable_knowledge(q: str | None = Query(None, max_length=200), page: int = Query(1, ge=1),
                         page_size: int = Query(30, ge=1, le=100), user: User = Depends(get_current_user)) -> dict:
    """The READY knowledge documents the "Search in" panel can select (search by name, paged)."""
    items, total = db_call(storage().documents.list_selectable, "KNOWLEDGE", None, q, page, page_size, utcnow())
    return page_of([{"doc_id": i["doc_id"], "file_name": i["file_name"], "file_type": i["file_type"],
                     "page_count": i["page_count"]} for i in items], total, page, page_size)


@router.get("/chat/sources/my-documents")
def selectable_my_documents(q: str | None = Query(None, max_length=200), page: int = Query(1, ge=1),
                            page_size: int = Query(30, ge=1, le=100), user: User = Depends(get_current_user)) -> dict:
    """The user's OWN READY, not expired uploads (My Uploads files and chat attachments). Never anybody else's."""
    items, total = db_call(storage().documents.list_selectable, "USER_UPLOAD", user.username, q, page, page_size, utcnow())
    return page_of([{"doc_id": i["doc_id"], "file_name": i["file_name"], "file_type": i["file_type"],
                     "page_count": i["page_count"], "origin": i["origin"], "expires_at": iso(i["expires_at"])}
                    for i in items], total, page, page_size)


@router.get("/chats/{session_id}/files")
def files_deleted_with_chat(session_id: int, user: User = Depends(get_current_user)) -> dict:
    """The attached files that would be deleted together with this chat (for the confirm dialog)."""
    files = db_call(attachments.files_to_delete, user, session_id)
    return {"files": [f["file_name"] for f in files]}


@router.delete("/chats/{session_id}", status_code=204)
def delete_chat(session_id: int, request: Request, user: User = Depends(get_current_user)) -> None:
    """Delete the chat. Its attached files go too, unless another chat of the user has them attached."""
    files = db_call(attachments.files_to_delete, user, session_id)      # 404 when the chat is not the user's
    db_call(history.delete_chat, user.user_id, session_id)
    db_call(attachments.delete_files, user, request, files, "chat deleted")
