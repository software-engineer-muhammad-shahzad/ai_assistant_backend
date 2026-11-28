"""Time helpers shared by every feature. All times in the database and the API are UTC."""
from __future__ import annotations

from datetime import datetime, timezone


def utcnow() -> datetime:
    """Naive UTC time, the form stored in the TIMESTAMP columns."""
    return datetime.now(timezone.utc).replace(tzinfo=None)


def iso(value: datetime | None) -> str | None:
    """UTC timestamp as text ending in Z."""
    return value.isoformat() + "Z" if value else None


def to_utc_naive(value: datetime | None) -> datetime | None:
    """A date-time from the API as naive UTC. Times without a zone are taken as UTC."""
    if value is None:
        return None
    if value.tzinfo is not None:
        value = value.astimezone(timezone.utc).replace(tzinfo=None)
    return value
