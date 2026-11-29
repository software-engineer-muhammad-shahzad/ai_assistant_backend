"""Small helpers for the HTTP routes of every feature."""
from __future__ import annotations

from dataclasses import dataclass

from fastapi import HTTPException, Query

PAGE_SIZES = (10, 20, 50, 100)      # the sizes a list can be asked for
DEFAULT_PAGE_SIZE = 20
MAX_PAGE = 1_000_000                # far beyond any real list; keeps the database offset a sensible number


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


@dataclass(frozen=True)
class Paging:
    page: int
    page_size: int


def paging(
    page: int = Query(1, ge=1, le=MAX_PAGE),
    page_size: int = Query(DEFAULT_PAGE_SIZE, ge=1,
                           description="10, 20, 50 or 100. Another size is rounded up; a larger one becomes 100."),
) -> Paging:
    """The query parameters of every paged list (use as  `at: Paging = Depends(paging)`)."""
    return Paging(page, next((size for size in PAGE_SIZES if page_size <= size), PAGE_SIZES[-1]))


def page_of(items: list, total: int, page: int, page_size: int) -> dict:
    """The shape of every paged list."""
    return {"items": items, "total": total, "page": page, "page_size": page_size}
