"""The numbers above a paged document list: they count ALL documents, not only the page on screen. The page also asks
how the files it was waiting for ended, so it can say "ready" or "failed" for a file on any page."""
from __future__ import annotations

from backend.storage import storage

MAX_NAMES = 100       # file names followed at one time


def summary(source_type: str, owner_user: str | None, watch: list[str] | None) -> dict:
    store = storage().documents
    result = store.counts_by_status(source_type, owner_user, MAX_NAMES)
    found = store.statuses_by_name(source_type, owner_user, (watch or [])[:MAX_NAMES])
    result["watched"] = [{"file_name": name, **found[name]} for name in sorted(found)]
    return result
