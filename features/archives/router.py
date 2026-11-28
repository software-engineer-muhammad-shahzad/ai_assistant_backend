"""/api/admin/archives - monthly archiving (ADMIN only). Every step is a button the administrator presses."""
from __future__ import annotations

from datetime import datetime, timedelta

from fastapi import APIRouter, Depends, HTTPException, Query, Request
from fastapi.responses import FileResponse, StreamingResponse

from backend.core.http import db_call
from backend.core.timeutil import to_utc_naive
from backend.features.archives import files, service
from backend.features.auth.deps import require_admin
from backend.features.users.models import User

router = APIRouter(prefix="/admin/archives", tags=["archives"])


@router.get("")
def list_archives(_: User = Depends(require_admin)) -> dict:
    """Every month that is ready, archived or deleted (both chats and activity records)."""
    rows = db_call(service.list_archives)
    return {"items": rows, "keep_months": {"chats": service.keep_months("chats"), "audit": service.keep_months("audit")}}


@router.get("/reminder")
def reminder(_: User = Depends(require_admin)) -> dict:
    """The months waiting to be archived (for the pop-up). Empty when nothing is due."""
    return {"items": db_call(service.reminders)}


@router.get("/search")
def search(type: str = Query("audit"), user: str | None = None, action: str | None = None,
           date_from: datetime | None = Query(None), date_to: datetime | None = Query(None),
           page: int = Query(1, ge=1), page_size: int = Query(25, ge=1, le=100), _: User = Depends(require_admin)) -> dict:
    """Search the archive files directly (no import). `date_to` as a plain date includes that whole day."""
    start, end = to_utc_naive(date_from), to_utc_naive(date_to)
    if end is not None and end == end.replace(hour=0, minute=0, second=0, microsecond=0):
        end += timedelta(days=1)
    return service.search(type, user, action, start, end, page, page_size)


@router.get("/view/{month}/{session_id}")
def view_chat(month: str, session_id: int, _: User = Depends(require_admin)) -> dict:
    """One archived conversation with its answers and sources."""
    return service.view_chat(month, session_id)


@router.post("/{kind}/{month}/archive")
def archive(kind: str, month: str, request: Request, admin: User = Depends(require_admin)) -> dict:
    return db_call(service.archive, kind, month, admin, request)


@router.post("/{kind}/{month}/verify")
def verify(kind: str, month: str, request: Request, admin: User = Depends(require_admin)) -> dict:
    return db_call(service.verify, kind, month, admin, request)


@router.post("/{kind}/{month}/delete")
def delete(kind: str, month: str, request: Request, admin: User = Depends(require_admin)) -> dict:
    return db_call(service.delete_from_database, kind, month, admin, request)


def _existing(kind: str, month: str):
    try:
        path = files.data_path(kind, month)
    except ValueError:
        raise HTTPException(status_code=404, detail="Unknown archive.")
    if not path.is_file():
        raise HTTPException(status_code=404, detail="This month has not been archived.")
    return path


@router.get("/{kind}/{month}/csv")
def download_csv(kind: str, month: str, _: User = Depends(require_admin)) -> StreamingResponse:
    """One row per question (chats) or per event (audit), UTF-8 with a byte order mark so Excel opens it correctly."""
    _existing(kind, month)
    name = "chats" if kind == "chats" else "activity"
    return StreamingResponse(service.csv_stream(kind, month), media_type="text/csv; charset=utf-8",
                             headers={"Content-Disposition": f'attachment; filename="{name}-{month}.csv"'})


@router.get("/{kind}/{month}/download")
def download_full(kind: str, month: str, _: User = Depends(require_admin)) -> FileResponse:
    """The complete archive file (.jsonl.gz)."""
    path = _existing(kind, month)
    return FileResponse(path, media_type="application/gzip", filename=f"{kind}-{month}.jsonl.gz")
