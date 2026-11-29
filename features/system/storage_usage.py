"""Database storage monitoring (PostgreSQL: the size of the database and the free space of its disk).

    GET /api/admin/storage      ADMIN only: how much is used, the breakdown, the free disk space, and an estimate of
                                how many more pages fit.

report() asks the storage layer (backend/storage/, storage().monitor) for the sizes and adds the arithmetic.
When less than PG_DISK_WARN_FREE_PERCENT of the disk is free, check_and_warn() writes ONE STORAGE_WARNING audit event
per day (UTC). It is called by the daily maintenance job and when an administrator opens the report.
"""
from __future__ import annotations

import threading

from fastapi import APIRouter, Depends, HTTPException

from backend.core.config import settings
from backend.core.timeutil import utcnow
from backend.features.audit import service as audit_log
from backend.features.audit.service import audit
from backend.features.auth.deps import require_admin
from backend.features.users.models import User
from backend.storage import storage

router = APIRouter(prefix="/admin", tags=["admin"])

MB = 1024 * 1024
GB = 1024 * MB

LABELS = {
    "DOCUMENTS": "Documents (file list)",
    "DOCUMENT_CHUNKS": "Document chunks (text + vectors)",
    "TEXT_INDEX": "Keyword search index (GIN)",
    "AUDIT_LOG": "Audit log (activity records)",
    "CHAT_HISTORY": "Chat history (questions and answers)",
    "OTHER": "Other (users, permissions, PostgreSQL system tables)",
}

_lock = threading.Lock()
_logged_on: str | None = None     # the UTC date (YYYY-MM-DD) of the last warning this process wrote


def report() -> dict:
    """The numbers for the Status page (all sizes in bytes and MB). PostgreSQL has no size limit: what matters is the
    free space of the disk that holds its data directory."""
    usage = storage().monitor.usage()
    used = usage["used_bytes"]
    disk = usage.get("disk") or {"available": False, "note": "The disk cannot be measured."}
    free_percent = disk.get("free_percent") if disk.get("available") else None
    detail = usage["chunk_detail"]
    # Chunks cost: their text and vectors (+ indexes) plus their keyword index, per stored chunk.
    chunk_count = usage["chunk_count"]
    chunk_bytes = usage["breakdown"]["DOCUMENT_CHUNKS"] + usage["breakdown"]["TEXT_INDEX"]
    avg_bytes = chunk_bytes / chunk_count if chunk_count else None
    chunks_per_page = usage["ready_chunks"] / usage["ready_pages"] if usage["ready_pages"] else None
    more_chunks = int(disk["free_bytes"] / avg_bytes) if avg_bytes and free_percent is not None else None
    more_pages = int(more_chunks / chunks_per_page) if more_chunks is not None and chunks_per_page else None
    return {
        "backend": "postgres",
        "used_bytes": used,
        "used_mb": round(used / MB, 2),
        "warn_free_percent": settings.pg_disk_warn_free_percent,
        "warning": free_percent is not None and free_percent < settings.pg_disk_warn_free_percent,
        "disk": ({"available": True, "path": disk["path"], "total_gb": round(disk["total_bytes"] / GB, 1),
                  "free_gb": round(disk["free_bytes"] / GB, 1), "free_percent": free_percent,
                  "used_percent": round(100 - free_percent, 2)} if free_percent is not None else
                 {"available": False, "note": disk.get("note")}),
        "breakdown": [{"key": key, "label": LABELS[key], "bytes": size, "mb": round(size / MB, 2),
                       "percent_of_used": round(size / used * 100, 1) if used else 0.0}
                      for key, size in usage["breakdown"].items()],
        "largest_tables": [{"name": t["name"], "mb": round(t["bytes"] / MB, 2)} for t in usage["largest_tables"]],
        "chunk_detail": {"table_mb": round(detail["table_bytes"] / MB, 2),
                         "vector_index_mb": round(detail["embedding_index_bytes"] / MB, 2),
                         "keyword_index_mb": round(detail["text_index_bytes"] / MB, 2)},
        "other_tables": [{"name": t["name"], "mb": round(t["bytes"] / MB, 2)} for t in usage["other_tables"]],
        "chunks": {"count": chunk_count, "avg_bytes_per_chunk": round(avg_bytes) if avg_bytes is not None else None,
                   "chunks_per_page": round(chunks_per_page, 2) if chunks_per_page is not None else None,
                   "pages_indexed": usage["ready_pages"]},
        "estimate": {"more_chunks": more_chunks, "more_pages": more_pages},
    }


def _already_logged_today(today_start) -> bool:
    _, total = audit_log.query(1, 1, user=None, department_id=None, action="STORAGE_WARNING",
                               date_from=today_start, date_to=None, success=None)
    return total > 0


def check_and_warn(data: dict | None = None) -> bool:
    """Write a STORAGE_WARNING audit event when the disk is nearly full, at most once per UTC day.
    Returns True when an event was written."""
    global _logged_on
    data = data or report()
    if not data["warning"]:
        return False
    now = utcnow()
    today = now.strftime("%Y-%m-%d")
    with _lock:
        if _logged_on == today:
            return False
        if _already_logged_today(now.replace(hour=0, minute=0, second=0, microsecond=0)):
            _logged_on = today
            return False
        details = {"backend": "postgres", "used_mb": data["used_mb"], "disk_free_percent": data["disk"]["free_percent"],
                   "disk_free_gb": data["disk"]["free_gb"], "warn_free_percent": data["warn_free_percent"]}
        audit(None, None, "STORAGE_WARNING", "STORAGE", None, True, details, actor_name="system")
        _logged_on = today
    print(f"[storage] WARNING: only {data['disk']['free_percent']}% of the disk of the PostgreSQL data directory is free "
          f"(warning level {data['warn_free_percent']:g}%).", flush=True)
    return True


@router.get("/storage")
def get_storage(_: User = Depends(require_admin)) -> dict:
    """ADMIN only. Database size, breakdown by table, free disk space and an estimate of how many more pages fit."""
    try:
        data = report()
    except Exception as exc:
        raise HTTPException(status_code=503, detail=f"Database error: {exc}")
    try:
        check_and_warn(data)
    except Exception as exc:  # the warning must never break the report
        print(f"[storage] could not write the warning: {exc}", flush=True)
    return data
