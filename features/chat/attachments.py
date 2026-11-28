"""Files attached with the paperclip in a chat, and what happens to them when the chat is deleted.

A chat attachment is a normal USER_UPLOAD document of the user with origin 'CHAT' (it also shows in My Uploads, with a
"From chat" badge). It expires after CHAT_ATTACHMENT_DAYS. The X on the chat chip only detaches it (history.attach with
None) and never deletes it. Deleting a CHAT deletes its attached files too, unless another chat still has them attached.
"""
from __future__ import annotations

from fastapi import HTTPException, Request

from backend.features.audit.service import audit
from backend.features.chat.history import NOT_FOUND
from backend.features.documents.user_files import remove_user_file
from backend.features.users.models import User
from backend.storage import storage


def files_to_delete(user: User, session_id: int) -> list[dict]:
    """The chat attachments that go with this chat (404 when the chat is not the user's)."""
    session = storage().chats.get_session(user.user_id, session_id)
    if session is None:
        raise HTTPException(status_code=404, detail=NOT_FOUND)
    return storage().documents.chat_files_of(user.username, user.user_id, session_id, session["attached_file_name"])


def delete_files(user: User, request: Request | None, files: list[dict], reason: str) -> int:
    """Delete these attachments (rows, chunks, vectors, file on disk) and write DOC_DELETE for each."""
    deleted = 0
    for item in files:
        row = storage().documents.delete_own(item["doc_id"], user.username)
        if row is None:
            continue
        remove_user_file(row["file_path"])
        audit(request, user, "DOC_DELETE", "DOCUMENT", item["doc_id"], True,
              {"file_name": row["file_name"], "source_type": "USER_UPLOAD", "origin": row["origin"], "reason": reason})
        deleted += 1
    return deleted
