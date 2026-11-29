"""/api/audit and /api/audit/export - the audit log (ADMIN only)."""
from __future__ import annotations

import csv
import io
import json
from datetime import datetime, timedelta
from typing import Iterator

from fastapi import APIRouter, Depends, HTTPException, Query
from fastapi.responses import StreamingResponse

from backend.core.http import Paging, db_call, page_of, paging
from backend.core.timeutil import local_details, local_text, local_zone_label, to_local, to_utc_naive, utcnow
from backend.features.audit import service as audit_log
from backend.features.auth.deps import require_admin
from backend.features.users.models import User

router = APIRouter(tags=["audit"])


def _filters(user: str | None, department_id: int | None, action: str | None,
             date_from: datetime | None, date_to: datetime | None, success: bool | None) -> dict:
    if action and action.upper() not in audit_log.ACTIONS:
        raise HTTPException(status_code=422, detail=f"Unknown action. Use one of: {', '.join(audit_log.ACTIONS)}")
    start, end = to_utc_naive(date_from), to_utc_naive(date_to)
    if end is not None and end == end.replace(hour=0, minute=0, second=0, microsecond=0):
        end += timedelta(days=1)   # "2026-11-11" means up to the end of that day
    return {"user": user, "department_id": department_id, "action": action,
            "date_from": start, "date_to": end, "success": success}


@router.get("/audit")
def get_audit(
    user: str | None = Query(None, description="employee number (partial match)"),
    department_id: int | None = None,
    action: str | None = None,
    date_from: datetime | None = Query(None, description="UTC, e.g. 2026-11-01 or 2026-11-01T08:00:00"),
    date_to: datetime | None = Query(None, description="UTC; a date alone includes that whole day"),
    success: bool | None = None,
    at: Paging = Depends(paging),
    _: User = Depends(require_admin),
) -> dict:
    items, total = db_call(audit_log.query, at.page, at.page_size,
                           **_filters(user, department_id, action, date_from, date_to, success))
    return page_of(items, total, at.page, at.page_size)


CSV_COLUMNS = ("audit_id", "event_time", "username", "full_name", "department", "user_role", "action", "target_type",
               "target_id", "success", "ip_address", "user_agent", "details")


def _safe(value) -> str:
    """Stop spreadsheet programs from running text that starts with = + - @ as a formula."""
    text = "" if value is None else str(value)
    return "'" + text if text[:1] in ("=", "+", "-", "@", "\t", "\r") else text


def _csv(rows: Iterator[dict]) -> Iterator[str]:
    buffer = io.StringIO()
    writer = csv.writer(buffer)
    writer.writerow([f"Time ({local_zone_label()})" if c == "event_time" else c for c in CSV_COLUMNS])
    yield buffer.getvalue()
    for row in rows:
        buffer.seek(0)
        buffer.truncate()
        details = row["details"]
        row = {**row, "event_time": local_text(row["event_time"]),
               "details": json.dumps(local_details(details), ensure_ascii=False) if details is not None else ""}
        writer.writerow([_safe(row.get(c)) for c in CSV_COLUMNS])
        yield buffer.getvalue()


@router.get("/audit/export")
def export_audit(
    user: str | None = None,
    department_id: int | None = None,
    action: str | None = None,
    date_from: datetime | None = None,
    date_to: datetime | None = None,
    success: bool | None = None,
    _: User = Depends(require_admin),
) -> StreamingResponse:
    """The same filters as GET /api/audit, as a CSV file (all matching rows)."""
    filters = _filters(user, department_id, action, date_from, date_to, success)
    name = f"audit_{to_local(utcnow()):%Y%m%d_%H%M%S}.csv"
    return StreamingResponse(
        _csv(audit_log.iter_all(**filters)),
        media_type="text/csv; charset=utf-8",
        headers={"Content-Disposition": f'attachment; filename="{name}"'},
    )
