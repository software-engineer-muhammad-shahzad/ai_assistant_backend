"""/api/my/documents - a user's own documents (any logged-in user, own documents only).

Files are kept in USER_UPLOADS_DIR/<employee_no>/ (source_type USER_UPLOAD) and
expire USER_UPLOAD_DAYS after the upload; the daily background job then removes
the document and its file. Another person's document is always "404 not found".
"""
from __future__ import annotations

from datetime import timedelta
from pathlib import Path

from fastapi import APIRouter, Depends, File, HTTPException, Query, Request, UploadFile

from backend.core.config import settings
from backend.core.http import Paging, db_call, page_of, paging
from backend.core.timeutil import iso, utcnow
from backend.features.audit.service import audit
from backend.features.auth.deps import get_current_user
from backend.features.documents.ingestion.pipeline import mark_pending
from backend.features.documents.ingestion.worker import enqueue
from backend.features.documents.summary import summary
from backend.features.documents.uploads import save_upload
from backend.features.documents.user_files import remove_user_file
from backend.features.users.models import User
from backend.storage import storage
from backend.storage.errors import StorageFull

router = APIRouter(prefix="/my/documents", tags=["my documents"])

def user_folder(user: User) -> Path:
    base = Path(settings.user_uploads_dir).resolve()
    folder = (base / user.employee_no).resolve()
    if not folder.is_relative_to(base):  # employee numbers are validated; belt and braces
        raise HTTPException(status_code=400, detail="Invalid employee number.")
    folder.mkdir(parents=True, exist_ok=True)
    return folder


def _db_error(exc: Exception) -> HTTPException:
    return HTTPException(status_code=503, detail=f"Database error: {exc}")


def _own(doc_id: int, user: User) -> dict:
    row = storage().documents.get_own(doc_id, user.username)
    if row is None:
        raise HTTPException(status_code=404, detail="Document not found.")
    return row


ORIGINS = ("UPLOADS", "CHAT")     # the My Uploads tab, or the paperclip in a chat


def _days(origin: str) -> int:
    """Chat attachments expire after CHAT_ATTACHMENT_DAYS, My Uploads files after USER_UPLOAD_DAYS."""
    return settings.chat_attachment_days if origin == "CHAT" else settings.user_upload_days


def _queue(dest: Path, user: User, origin: str = "UPLOADS") -> None:
    expires = utcnow() + timedelta(days=_days(origin))
    mark_pending(dest, "USER_UPLOAD", user.username, expires, origin)
    enqueue(dest, force=True, source_type="USER_UPLOAD", owner_user=user.username, expires_at=expires)


def _exists(dest: Path, user: User) -> bool:
    return storage().documents.user_upload_exists(user.username, str(dest.resolve()))


@router.get("")
def list_my_documents(at: Paging = Depends(paging), user: User = Depends(get_current_user)) -> dict:
    """One page of your own documents, newest first."""
    rows, total = db_call(storage().documents.list_own_page, user.username, at.page, at.page_size)
    titles = db_call(storage().chats.titles, user.user_id, [r["chat_session_id"] for r in rows if r["chat_session_id"]])
    for item in rows:
        for key in ("uploaded_at", "indexed_at", "expires_at"):
            item[key] = iso(item[key])
        item["chat_title"] = titles.get(item["chat_session_id"])      # None when the chat was deleted
    return page_of(rows, total, at.page, at.page_size)


@router.get("/summary")
def my_documents_summary(watch: list[str] | None = Query(None, description="file names to report the status of"),
                         user: User = Depends(get_current_user)) -> dict:
    """Totals of your own documents (all of them, whatever page is shown)."""
    return db_call(summary, "USER_UPLOAD", user.username, watch)


@router.get("/status")
def my_document_status(file_name: str, user: User = Depends(get_current_user)) -> dict:
    """How far the reading of one of your uploads is (the chat shows Uploading -> Reading -> Ready)."""
    from backend.features.chat.history import STATE_OF, current_document
    try:
        row = current_document(user.username, file_name)
    except Exception as exc:
        raise _db_error(exc)
    if row is None:
        raise HTTPException(status_code=404, detail="Document not found.")
    return {"doc_id": row["doc_id"], "file_name": row["file_name"], "state": STATE_OF.get(row["status"], "failed"),
            "error": row["error_message"], "pages": row["page_count"]}


@router.post("")
def upload_my_documents(request: Request, files: list[UploadFile] = File(...),
                        origin: str = Query("UPLOADS", description="UPLOADS (My Uploads tab) or CHAT (paperclip in a chat)"),
                        user: User = Depends(get_current_user)) -> dict:
    """Upload one or more documents. Same file name = replaces your earlier one."""
    origin = origin.upper()
    if origin not in ORIGINS:
        raise HTTPException(status_code=422, detail="origin must be UPLOADS or CHAT.")
    folder = user_folder(user)
    limit = settings.max_upload_mb * 1024 * 1024
    accepted, rejected = [], []
    for upload in files:
        name = upload.filename or "(no name)"
        dest, size, error = save_upload(upload, folder, limit)
        if error or dest is None:
            rejected.append({"file_name": name, "reason": error})
            audit(request, user, "DOC_UPLOAD", "DOCUMENT", None, False,
                  {"file_name": name, "source_type": "USER_UPLOAD", "origin": origin, "reason": error})
            continue
        try:
            replacing = _exists(dest, user)
            _queue(dest, user, origin)
        except Exception as exc:
            reason = str(exc) if isinstance(exc, StorageFull) else f"Database error: {exc}"
            rejected.append({"file_name": name, "reason": reason})
            audit(request, user, "DOC_UPLOAD", "DOCUMENT", None, False,
                  {"file_name": name, "source_type": "USER_UPLOAD", "origin": origin, "reason": reason})
            continue
        accepted.append({"file_name": dest.name, "size_bytes": size})
        audit(request, user, "DOC_REPLACE" if replacing else "DOC_UPLOAD", "DOCUMENT", None, True,
              {"file_name": dest.name, "size_bytes": size, "source_type": "USER_UPLOAD", "origin": origin})
    return {"accepted": accepted, "rejected": rejected, "origin": origin,
            "expires_in_days": _days(origin)}


@router.put("/{doc_id}")
def replace_my_document(doc_id: int, request: Request, file: UploadFile = File(...),
                        user: User = Depends(get_current_user)) -> dict:
    """Replace one of your documents with a new version (the expiry restarts)."""
    try:
        old = _own(doc_id, user)
        old_name, old_path, origin = old["file_name"], old["file_path"], old["origin"]
    except HTTPException:
        raise
    except Exception as exc:
        raise _db_error(exc)

    dest, size, error = save_upload(file, user_folder(user), settings.max_upload_mb * 1024 * 1024)
    if error or dest is None:
        audit(request, user, "DOC_REPLACE", "DOCUMENT", doc_id, False,
              {"file_name": file.filename, "source_type": "USER_UPLOAD", "origin": origin, "reason": error})
        raise HTTPException(status_code=422, detail=error)
    try:
        _queue(dest, user, origin)
        if dest.resolve() != Path(old_path).resolve():
            # the new version has another file name: remove the old document and its file
            storage().documents.delete_own(doc_id, user.username)
            remove_user_file(old_path)
    except Exception as exc:
        audit(request, user, "DOC_REPLACE", "DOCUMENT", doc_id, False,
              {"file_name": dest.name, "source_type": "USER_UPLOAD", "origin": origin, "reason": str(exc)[:300]})
        raise _db_error(exc)
    audit(request, user, "DOC_REPLACE", "DOCUMENT", doc_id, True,
          {"file_name": dest.name, "replaced_file_name": old_name, "size_bytes": size,
           "source_type": "USER_UPLOAD", "origin": origin})
    return {"replaced": True, "file_name": dest.name, "expires_in_days": _days(origin)}


@router.delete("/{doc_id}")
def delete_my_document(doc_id: int, request: Request, user: User = Depends(get_current_user)) -> dict:
    try:
        deleted = storage().documents.delete_own(doc_id, user.username)
    except Exception as exc:
        raise _db_error(exc)
    if deleted is None:
        raise HTTPException(status_code=404, detail="Document not found.")
    file_name, file_path = deleted["file_name"], deleted["file_path"]
    removed = remove_user_file(file_path)
    audit(request, user, "DOC_DELETE", "DOCUMENT", doc_id, True,
          {"file_name": file_name, "source_type": "USER_UPLOAD", "origin": deleted["origin"], "reason": "user"})
    return {"deleted": True, "file_removed": removed}
