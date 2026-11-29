"""Knowledge base document routes (mounted under /api/documents).

Uploaded files are not stored: they sit in a temporary folder (UPLOAD_STAGING_DIR)
only while they are indexed, then they are deleted. The database keeps the text
chunks and vectors.

Database calls are blocking, so these are plain `def` endpoints: FastAPI runs
them in a thread pool.
"""
from __future__ import annotations

from pathlib import Path
from typing import Literal

from fastapi import APIRouter, Depends, File, HTTPException, Query, Request, UploadFile

from backend.core.config import settings
from backend.core.http import Paging, db_call, page_of, paging
from backend.features.audit.service import audit
from backend.features.auth.deps import get_current_user, require_knowledge_manager
from backend.features.documents.ingestion.pipeline import mark_pending
from backend.features.documents.ingestion.worker import enqueue, staging_dir
from backend.features.documents.summary import summary
from backend.features.documents.uploads import save_upload
from backend.features.users.models import User
from backend.storage import storage
from backend.storage.errors import StorageFull

router = APIRouter(prefix="/documents", tags=["documents"])

def _managed_folders() -> list[Path]:
    """Folders whose files this app may delete: the upload staging folder, and
    the knowledge base folder (older uploads were saved there). Nothing is created."""
    return [Path(settings.upload_staging_dir).resolve(),
            Path(settings.knowledge_base_dir).resolve()]


def _knowledge_exists(path: Path) -> bool:
    return storage().documents.knowledge_exists(str(path.resolve()))


@router.post("/upload")
def upload_documents(
    request: Request,
    files: list[UploadFile] = File(...),
    user: User = Depends(require_knowledge_manager),
) -> dict:
    """ADMIN, or a USER with an active MANAGE_KNOWLEDGE permission. A file with the
    same name as an existing knowledge document replaces it. Save the files in a temporary folder (NOT the knowledge base folder), then
    index them in the background, one at a time. Each file is deleted as soon as it
    has been processed (indexed or failed); only the database keeps the content."""
    folder = staging_dir()
    limit = settings.max_upload_mb * 1024 * 1024
    accepted: list[dict] = []
    rejected: list[dict] = []

    for upload in files:
        name = upload.filename or "(no name)"
        dest, size, error = save_upload(upload, folder, limit)
        if error or dest is None:
            rejected.append({"file_name": name, "reason": error})
            audit(request, user, "DOC_UPLOAD", "DOCUMENT", None, False,
                  {"file_name": name, "source_type": "KNOWLEDGE", "reason": error})
            continue
        try:
            replacing = _knowledge_exists(dest)
            mark_pending(dest)  # visible in the list as PENDING right away
            enqueue(dest)
        except Exception as exc:
            reason = str(exc) if isinstance(exc, StorageFull) else f"Database error: {exc}"
            rejected.append({"file_name": name, "reason": reason})
            audit(request, user, "DOC_UPLOAD", "DOCUMENT", None, False,
                  {"file_name": name, "source_type": "KNOWLEDGE", "reason": reason})
            continue
        accepted.append({"file_name": dest.name, "size_bytes": size})
        audit(request, user, "DOC_REPLACE" if replacing else "DOC_UPLOAD", "DOCUMENT", None, True,
              {"file_name": dest.name, "size_bytes": size, "source_type": "KNOWLEDGE"})

    return {"accepted": accepted, "rejected": rejected}


@router.get("")
def list_documents(
    source_type: str | None = Query(default=None),
    q: str | None = Query(None, max_length=200, description="part of the file name"),
    status: Literal["ready", "processing", "pending", "failed", "archived"] | None = None,
    kind: Literal["pdf", "docx", "pptx", "xlsx", "csv", "txt", "image"] | None = None,
    at: Paging = Depends(paging),
    user: User = Depends(get_current_user),
) -> dict:
    """One page of the knowledge base documents plus the caller's own chat files, newest first.
    Other people's chat files are never listed. Optional ?source_type=KNOWLEDGE."""
    rows, total = db_call(storage().documents.list_visible_page, user.username, source_type, q, status, kind,
                          at.page, at.page_size)
    for item in rows:
        file_path = item.pop("file_path")
        # Re-index needs the original file. Indexed uploads are not
        # kept on disk, so only documents whose file still exists can be re-indexed.
        item["can_reindex"] = bool(file_path) and Path(file_path).is_file()
    return page_of(rows, total, at.page, at.page_size)


@router.get("/summary")
def knowledge_summary(watch: list[str] | None = Query(None, description="file names to report the status of"),
                      _: User = Depends(get_current_user)) -> dict:
    """Totals of the whole knowledge base (documents, chunks, failed, still being read)."""
    return db_call(summary, "KNOWLEDGE", None, watch)


def _get_document(doc_id: int) -> dict:
    row = storage().documents.get(doc_id)
    if row is None:
        raise HTTPException(status_code=404, detail="Document not found.")
    return row


@router.delete("/{doc_id}")
def delete_document(doc_id: int, request: Request, user: User = Depends(require_knowledge_manager)) -> dict:
    """ADMIN, or a USER with an active MANAGE_KNOWLEDGE permission (knowledge base
    documents only). Delete the row (chunks cascade) and the file, if it is still in a folder this app manages."""
    try:
        deleted = storage().documents.delete_knowledge(doc_id)
    except Exception as exc:
        raise HTTPException(status_code=503, detail=f"Database error: {exc}")
    if deleted is None:  # does not exist, or it is not a knowledge document
        raise HTTPException(status_code=404, detail="Document not found.")
    file_path, source_type, still_used = deleted.file_path, deleted.source_type, deleted.still_used

    audit(request, user, "DOC_DELETE", "DOCUMENT", doc_id, True,
          {"file_name": Path(file_path).name, "source_type": source_type})
    file_removed = False
    path = Path(file_path)
    try:
        resolved = path.resolve()
        inside = any(resolved.is_relative_to(folder) for folder in _managed_folders())
        if inside and not still_used and path.is_file():
            path.unlink()
            file_removed = True
    except OSError:
        pass  # file locked (still being processed) - the database row is already gone
    return {"deleted": True, "file_removed": file_removed}


@router.post("/{doc_id}/reindex")
def reindex_document(doc_id: int, request: Request, user: User = Depends(require_knowledge_manager)) -> dict:
    """ADMIN, or a USER with an active MANAGE_KNOWLEDGE permission. Process the file again, even if it has not changed."""
    try:
        document = _get_document(doc_id)
        file_path, source_type = document["file_path"], document["source_type"]
        if source_type != "KNOWLEDGE":
            raise HTTPException(
                status_code=400,
                detail="Only knowledge base documents can be re-indexed here.",
            )
        if not Path(file_path).is_file():
            raise HTTPException(
                status_code=409,
                detail=(
                    "The original file is no longer stored (it is removed after "
                    "indexing). Upload the file again to re-index it."
                ),
            )
        storage().documents.set_pending(doc_id)
    except HTTPException:
        raise
    except Exception as exc:
        raise HTTPException(status_code=503, detail=f"Database error: {exc}")

    enqueue(file_path, force=True)
    audit(request, user, "DOC_REINDEX", "DOCUMENT", doc_id, True,
          {"file_name": Path(file_path).name, "source_type": source_type})
    return {"queued": True, "doc_id": doc_id}
