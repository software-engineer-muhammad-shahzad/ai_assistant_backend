"""The archive files (outside the database): ARCHIVE_DIR/chats/YYYY-MM.jsonl.gz and ARCHIVE_DIR/audit/YYYY-MM.jsonl.gz.

Every month has the data file and a small `YYYY-MM.manifest.json` (counts, checksum, who archived it, whether it was
verified, whether the rows were deleted from the database, and the moments the month covers). A month is a calendar
month in DISPLAY_TIMEZONE; the times inside the data file are UTC, as stored. A line of the data file is one complete record
(one chat with all its messages, or one audit event). Files are written to a temporary name first and renamed at the
end, so a half-written archive is never mistaken for a good one. This module does not touch the database.
"""
from __future__ import annotations

import gzip
import hashlib
import json
import os
import re
from collections.abc import Iterable, Iterator
from datetime import date, datetime
from pathlib import Path

from backend.core.config import settings
from backend.core.timeutil import iso, local_to_utc

KINDS = ("chats", "audit")
MONTH_RE = re.compile(r"^\d{4}-(0[1-9]|1[0-2])$")
MAX_QUESTION_CHARS = 2000


def check(kind: str, month: str) -> None:
    if kind not in KINDS or not MONTH_RE.match(month):
        raise ValueError("Unknown archive.")


def folder(kind: str) -> Path:
    return Path(settings.archive_dir) / kind


def data_path(kind: str, month: str) -> Path:
    check(kind, month)
    return folder(kind) / f"{month}.jsonl.gz"


def manifest_path(kind: str, month: str) -> Path:
    check(kind, month)
    return folder(kind) / f"{month}.manifest.json"


# ------------------------------------------------------------------ months

def month_bounds(month: str) -> tuple[datetime, datetime]:
    """(first moment of the month, first moment of the next month) of the calendar month in DISPLAY_TIMEZONE, as naive
    UTC (what the database holds). For Asia/Karachi, September 2026 runs from 31 Aug 19:00 to 30 Sep 19:00 UTC."""
    year, number = int(month[:4]), int(month[5:])
    start = datetime(year, number, 1)
    end = datetime(year + (number == 12), number % 12 + 1, 1)
    return local_to_utc(start), local_to_utc(end)


def bounds_of(month: str, manifest: dict | None) -> tuple[datetime, datetime]:
    """The moments an archived month covers: the ones written in its manifest, so that a later change of
    DISPLAY_TIMEZONE can never make "delete" touch other rows than the file holds."""
    if manifest and manifest.get("start_utc") and manifest.get("end_utc"):
        return tuple(datetime.fromisoformat(manifest[key].rstrip("Z")) for key in ("start_utc", "end_utc"))
    return month_bounds(month)


def month_of(day: date) -> str:
    return f"{day.year:04d}-{day.month:02d}"


def add_months(month: str, count: int) -> str:
    index = int(month[:4]) * 12 + int(month[5:]) - 1 + count
    return f"{index // 12:04d}-{index % 12 + 1:02d}"


# ------------------------------------------------------------------ manifests

def read_manifest(kind: str, month: str) -> dict | None:
    try:
        return json.loads(manifest_path(kind, month).read_text(encoding="utf-8"))
    except (FileNotFoundError, ValueError):
        return None


def write_manifest(kind: str, month: str, manifest: dict) -> None:
    path = manifest_path(kind, month)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    os.replace(tmp, path)


def manifests(kind: str) -> list[dict]:
    found = []
    if folder(kind).is_dir():
        for path in sorted(folder(kind).glob("*.manifest.json")):
            month = path.name.split(".")[0]
            if MONTH_RE.match(month) and (m := read_manifest(kind, month)):
                found.append(m)
    return found


# ------------------------------------------------------------------ data files

def _default(value):
    if isinstance(value, datetime):
        return iso(value)
    raise TypeError(f"cannot store {type(value).__name__}")


def write_records(kind: str, month: str, records: Iterable[dict]) -> dict:
    """Write the records to the month's file. Returns {"records", "messages", "size_bytes", "sha256"}."""
    path = data_path(kind, month)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    count = messages = 0
    try:
        with gzip.open(tmp, "wt", encoding="utf-8", newline="\n") as out:
            for record in records:
                out.write(json.dumps(record, ensure_ascii=False, default=_default) + "\n")
                count += 1
                messages += len(record.get("messages", ()))
        os.replace(tmp, path)
    except BaseException:
        tmp.unlink(missing_ok=True)
        raise
    return {"records": count, "messages": messages, "size_bytes": path.stat().st_size, "sha256": sha256(path)}


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as source:
        for block in iter(lambda: source.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def read_records(kind: str, month: str) -> Iterator[dict]:
    """The records of a month's archive (raises when the file is missing or damaged)."""
    with gzip.open(data_path(kind, month), "rt", encoding="utf-8") as source:
        for line in source:
            if line.strip():
                yield json.loads(line)


def size_of(kind: str, month: str) -> int | None:
    try:
        return data_path(kind, month).stat().st_size
    except OSError:
        return None


# ------------------------------------------------------------------ questions of archived chats

_question_cache: dict[tuple, dict[int, str]] = {}


def question_index(month: str) -> dict[int, str]:
    """{message_id: question text} of one archived month (cached until the file changes)."""
    path = data_path("chats", month)
    try:
        stat = path.stat()
    except OSError:
        return {}
    key = (str(path), stat.st_mtime_ns, stat.st_size)
    if key not in _question_cache:
        for old in [k for k in _question_cache if k[0] == key[0]]:
            del _question_cache[old]
        index: dict[int, str] = {}
        try:
            for chat in read_records("chats", month):
                for message in chat.get("messages", ()):
                    if message.get("role") == "user":
                        index[int(message["message_id"])] = (message.get("content") or "")[:MAX_QUESTION_CHARS]
        except (OSError, ValueError, EOFError):
            index = {}
        _question_cache[key] = index
    return _question_cache[key]


def find_questions(message_ids: set[int]) -> dict[int, str]:
    """The question texts that are in the archives (newest month first)."""
    found: dict[int, str] = {}
    for manifest in sorted(manifests("chats"), key=lambda m: m["month"], reverse=True):
        if len(found) == len(message_ids):
            break
        index = question_index(manifest["month"])
        for message_id in message_ids - found.keys():
            if message_id in index:
                found[message_id] = index[message_id]
    return found
