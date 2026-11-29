"""The records database (Oracle 12c, read-only): the hook for the future query catalog.

Today the "Database records" choice in the sidebar is shown disabled ("coming soon") and RECORDS_ENABLED is false. The chat
route already accepts `records: true` in the selection: the answer then says that the database records are not connected yet.

When the 12c connection and its query catalog exist, set RECORDS_ENABLED=true and implement query_catalog(): it takes the
question and returns a table, which the chat shows TOGETHER with the document answer:

    {"title": "Open work orders", "columns": [{"key": "id", "label": "Order"}, ...], "rows": [{"id": 1, ...}, ...]}

(the stream_answer() event is {"type": "table", **that dict}; the page already has a table component for it).
The 12c connection is separate from the chatbot's own database (it never goes through backend/storage/).
"""
from __future__ import annotations

from backend.core.config import settings

NOT_CONNECTED = settings.profile.texts["records_not_connected"]        # both from the department profile
NO_MATCH = settings.profile.texts["records_no_match"]


def available() -> bool:
    return settings.records_enabled


def query_catalog(question: str, user_name: str) -> dict | None:
    """HOOK: the table for this question from the Oracle 12c query catalog, or None when no catalog entry fits.
    Not implemented yet: there is no 12c connection."""
    return None
