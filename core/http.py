"""Small helpers for the HTTP routes of every feature."""
from __future__ import annotations

from fastapi import HTTPException


def db_call(call, *args, conflicts: dict | None = None, **kwargs):
    """Run a storage call for a route. A database error becomes a 503; an exception listed in
    `conflicts` ({ExceptionType: "message"}) becomes a 409; an HTTPException passes through."""
    try:
        return call(*args, **kwargs)
    except HTTPException:
        raise
    except Exception as exc:
        for exc_type, detail in (conflicts or {}).items():
            if isinstance(exc, exc_type):
                raise HTTPException(status_code=409, detail=detail)
        raise HTTPException(status_code=503, detail=f"Database error: {exc}")


def page_of(items: list, total: int, page: int, page_size: int) -> dict:
    """The shape of every paged list."""
    return {"items": items, "total": total, "page": page, "page_size": page_size}
