"""Time helpers shared by every feature. All times in the database and the API are UTC.

What people read (CSV exports) and the calendar months of the archive use DISPLAY_TIMEZONE; the functions for that
are at the end of this file. Nothing here depends on the time zone of the computer."""
from __future__ import annotations

from datetime import date, datetime, timezone
from zoneinfo import ZoneInfo

from backend.core.config import settings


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


# ------------------------------------------------------------------ DISPLAY_TIMEZONE

def to_local(value: datetime) -> datetime:
    """A naive UTC time as the (naive) clock time in DISPLAY_TIMEZONE."""
    return value.replace(tzinfo=timezone.utc).astimezone(ZoneInfo(settings.display_timezone)).replace(tzinfo=None)


def local_to_utc(value: datetime) -> datetime:
    """A (naive) clock time in DISPLAY_TIMEZONE as naive UTC."""
    return to_utc_naive(value.replace(tzinfo=ZoneInfo(settings.display_timezone)))


def local_today() -> date:
    return to_local(utcnow()).date()


def local_text(value: datetime | str | None) -> str:
    """"2026-11-29 14:35:07" in DISPLAY_TIMEZONE, from a naive UTC time or the text the API and the archive files use
    ("2026-11-29T09:35:07Z"). "" for nothing; text that is not a time comes back unchanged."""
    if not value:
        return ""
    if isinstance(value, str):
        try:
            value = to_utc_naive(datetime.fromisoformat(value.replace("Z", "+00:00")))
        except ValueError:
            return value
    return to_local(value).strftime("%Y-%m-%d %H:%M:%S")


def local_zone_label() -> str:
    """The short name for a column heading: "PKT" for Asia/Karachi."""
    return datetime.now(ZoneInfo(settings.display_timezone)).tzname()


def local_details(details):
    """The details of an audit event for a CSV: its times (valid_from, valid_until, ..._at) in DISPLAY_TIMEZONE."""
    if isinstance(details, dict):
        return {key: local_text(value) if isinstance(value, str) and (key == "valid_from" or key.endswith(("_until", "_at")))
                else local_details(value) for key, value in details.items()}
    if isinstance(details, list):
        return [local_details(item) for item in details]
    return details
