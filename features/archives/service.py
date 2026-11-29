"""Monthly archiving, step by step. The administrator does every step; nothing here runs by itself.

  ready to archive  ->  Archive now  ->  archived (+ verified automatically)  ->  Delete from database  ->  deleted

* A month is the calendar month in DISPLAY_TIMEZONE (Pakistan): 00:30 on 1 September belongs to September.
* Only COMPLETE calendar months older than the keep period can be archived. With CHAT_KEEP_MONTHS = 2 on 1 December
  the months October and November stay in the database; September and older are ready.
* A chat belongs to the month of its LAST use (so a conversation is never split between two months).
* Archive now writes the complete records to a compressed file, then reads it back and compares it with the database
  (verify). Nothing is deleted by that.
* Delete from database is refused unless the month is verified, and the file is checked once more right before.

All database access goes through storage() (chats, audit); the files are handled by archives/files.py.
"""
from __future__ import annotations

import csv
import heapq
import io
import json
from collections.abc import Iterator
from datetime import date, datetime

from fastapi import HTTPException, Request

from backend.core.config import settings
from backend.core.timeutil import iso, local_details, local_text, local_today, local_zone_label, utcnow
from backend.features.archives import files
from backend.features.audit import service as audit_log
from backend.features.audit.service import audit
from backend.features.users.models import User
from backend.storage import storage

BATCH = 1000
STRONG_AFTER_DAYS = 7          # a month that waited this long gets a stronger warning
MONTH_NAMES = ("January", "February", "March", "April", "May", "June", "July", "August", "September",
               "October", "November", "December")
STATUS_READY, STATUS_ARCHIVED, STATUS_VERIFIED, STATUS_DELETED = "ready", "archived", "verified", "deleted"


def today() -> date:
    return local_today()


def month_label(month: str) -> str:
    return f"{MONTH_NAMES[int(month[5:]) - 1]} {month[:4]}"


def keep_months(kind: str) -> int:
    return settings.chat_keep_months if kind == "chats" else settings.audit_keep_months


def first_kept_month(kind: str, now: date | None = None) -> str:
    """The oldest month that stays in the database. Every month before it is complete and ready."""
    return files.add_months(files.month_of(now or today()), -keep_months(kind))


def cutoff(kind: str, now: date | None = None) -> datetime:
    return files.month_bounds(first_kept_month(kind, now))[0]


def is_ready_month(kind: str, month: str, now: date | None = None) -> bool:
    return month < first_kept_month(kind, now)


def ready_since(kind: str, month: str) -> date:
    """The day the month became ready: the 1st of the month after the keep period."""
    year, number = (int(x) for x in files.add_months(month, keep_months(kind) + 1).split("-"))
    return date(year, number, 1)


# ------------------------------------------------------------------ database numbers

def _db_counts(kind: str, month: str, manifest: dict | None = None) -> dict:
    """The rows of the month in the database; with a manifest, of exactly the moments that archive covers."""
    start, end = files.bounds_of(month, manifest)
    if kind == "chats":
        chats, messages = storage().chats.count_range(start, end)
        return {"records": chats, "messages": messages}
    return {"records": storage().audit.count_range(start, end), "messages": 0}


def _db_months(kind: str) -> dict[str, dict]:
    before = cutoff(kind)
    store = storage().chats if kind == "chats" else storage().audit
    rows = store.month_summary(before, settings.display_timezone)
    return {r["month"]: r for r in rows}


# ------------------------------------------------------------------ the list

def _row(kind: str, month: str, manifest: dict | None, db: dict | None) -> dict:
    row = {"type": kind, "month": month, "label": month_label(month), "records": 0, "messages": 0, "size_bytes": None,
           "status": STATUS_READY, "verify_error": None, "created_at": None, "created_by": None,
           "verified_at": None, "deleted_at": None, "file": None, "ready_since": None, "days_waiting": None,
           "db_records": db["records"] if db else 0, "db_messages": db.get("messages", 0) if db else 0}
    if manifest is None:
        row["records"], row["messages"] = row["db_records"], row["db_messages"]
        since = ready_since(kind, month)
        row["ready_since"], row["days_waiting"] = since.isoformat(), max(0, (today() - since).days)
        return row
    row.update(records=manifest["records"], messages=manifest.get("messages", 0), size_bytes=files.size_of(kind, month),
               created_at=manifest.get("created_at"), created_by=manifest.get("created_by"),
               verified_at=manifest.get("verified_at"), deleted_at=manifest.get("deleted_at"),
               file=manifest.get("file"), verify_error=manifest.get("verify_error"))
    if manifest.get("deleted_at"):
        row["status"] = STATUS_DELETED
    elif manifest.get("verified"):
        row["status"] = STATUS_VERIFIED
    else:
        row["status"] = STATUS_ARCHIVED
    return row


def list_archives() -> list[dict]:
    """Every month that is ready, archived or deleted, newest month first."""
    rows = []
    for kind in files.KINDS:
        db_months = _db_months(kind)
        known = {m["month"]: m for m in files.manifests(kind)}
        for month in sorted(set(db_months) | set(known)):
            rows.append(_row(kind, month, known.get(month), db_months.get(month)))
    return sorted(rows, key=lambda r: (r["month"], r["type"]), reverse=True)


def get_row(kind: str, month: str) -> dict:
    manifest = files.read_manifest(kind, month)
    return _row(kind, month, manifest, _db_counts(kind, month, manifest))


# ------------------------------------------------------------------ the reminder

def reminders(now: date | None = None) -> list[dict]:
    """The months that are ready and still not archived (what the pop-up shows to administrators).
    After STRONG_AFTER_DAYS days without action the item is `strong`."""
    now = now or today()
    found = []
    for kind in files.KINDS:
        known = {m["month"] for m in files.manifests(kind)}
        for month, db in _db_months(kind).items():
            if month in known or not db["records"]:
                continue
            since = ready_since(kind, month)
            waited = max(0, (now - since).days)
            found.append({"type": kind, "month": month, "label": month_label(month), "records": db["records"],
                          "ready_since": since.isoformat(), "days_waiting": waited, "strong": waited >= STRONG_AFTER_DAYS})
    return sorted(found, key=lambda r: (r["month"], r["type"]))


# ------------------------------------------------------------------ records written to the archive

def _chat_record(chat: dict) -> dict:
    return {
        "session_id": chat["session_id"], "title": chat["title"], "created_at": iso(chat["created_at"]),
        "updated_at": iso(chat["updated_at"]), "deleted_by_user": chat["is_deleted"],
        "user": {"user_id": chat["user_id"], "employee_no": chat["employee_no"], "username": chat["username"],
                 "full_name": chat["full_name"], "department": chat["department"]},
        "messages": [{"message_id": m["message_id"], "role": m["role"], "content": m["content"],
                      "search_query": m["search_query"], "sources": m["used_sources"] or [],
                      "other_sources": m["other_sources"] or [], "followups": m["followups"] or [],
                      "answer_found": m["answer_found"], "model": m["model"], "search_in": m.get("search_in"),
                      "created_at": iso(m["created_at"])}
                     for m in chat["messages"]],
    }


def _audit_record(row: dict) -> dict:
    parsed = audit_log.parse_row(row)       # event_time as text, details as JSON
    return {**parsed, "success": bool(parsed["success"])}


def _source_records(kind: str, start: datetime, end: datetime) -> Iterator[dict]:
    if kind == "chats":
        for chat in storage().chats.iter_range(start, end):
            yield _chat_record(chat)
    else:
        for row in storage().audit.iter_range(start, end, BATCH):
            yield _audit_record(row)


# ------------------------------------------------------------------ the steps

def _validate(kind: str, month: str) -> None:
    try:
        files.check(kind, month)
    except ValueError:
        raise HTTPException(status_code=404, detail="Unknown archive.")


def _event(request: Request | None, admin: User, action: str, kind: str, month: str, ok: bool, details: dict) -> None:
    audit(request, admin, action, "ARCHIVE", f"{kind}:{month}", ok, {"type": kind, "month": month, **details})


def archive(kind: str, month: str, admin: User, request: Request | None = None) -> dict:
    """Write the month to its archive file, then verify it. Deletes nothing."""
    _validate(kind, month)
    if not is_ready_month(kind, month):
        raise HTTPException(status_code=422, detail=f"{month_label(month)} is not ready: only complete months older than "
                                                    f"the last {keep_months(kind)} months can be archived.")
    existing = files.read_manifest(kind, month)
    if existing and existing.get("deleted_at"):
        raise HTTPException(status_code=409, detail=f"{month_label(month)} is already archived and deleted from the database.")
    counts = _db_counts(kind, month)
    if existing and existing.get("verified") and counts["records"] == existing["records"] \
            and counts["messages"] == existing.get("messages", 0):
        raise HTTPException(status_code=409, detail=f"{month_label(month)} is already archived and verified.")
    if counts["records"] == 0:
        raise HTTPException(status_code=409, detail=f"There is nothing to archive for {month_label(month)}.")

    start, end = files.month_bounds(month)
    try:
        written = files.write_records(kind, month, _source_records(kind, start, end))
    except Exception as exc:
        reason = f"{type(exc).__name__}: {exc}"[:300]
        _event(request, admin, "ARCHIVE_FAILED", kind, month, False, {"step": "write", "reason": reason})
        raise HTTPException(status_code=500, detail=f"The archive could not be written: {reason}")
    manifest = {"type": kind, "month": month, "file": f"{month}.jsonl.gz", **written, "created_at": iso(utcnow()),
                "created_by": admin.username, "verified": False, "verified_at": None, "verify_error": None,
                "deleted_at": None, "deleted_by": None, "time_zone": settings.display_timezone,
                "start_utc": iso(start), "end_utc": iso(end)}
    files.write_manifest(kind, month, manifest)
    _event(request, admin, "ARCHIVE_CREATED", kind, month, True,
           {"file": manifest["file"], "records": written["records"], "messages": written["messages"],
            "size_bytes": written["size_bytes"], "admin": admin.username})
    verify(kind, month, admin, request)
    return get_row(kind, month)


def _check_file(kind: str, month: str, manifest: dict, compare_database: bool) -> str | None:
    """Read the whole file back. Returns the reason it is not good, or None when it is."""
    path = files.data_path(kind, month)
    try:
        if not path.is_file():
            return "The archive file is missing."
        if files.sha256(path) != manifest.get("sha256"):
            return "The file changed after it was written (checksum differs)."
        records = messages = 0
        for record in files.read_records(kind, month):
            records += 1
            messages += len(record.get("messages", ()))
    except Exception as exc:
        return f"The file cannot be read back: {type(exc).__name__}: {exc}"[:300]
    if records != manifest["records"] or messages != manifest.get("messages", 0):
        return f"The file has {records} records, expected {manifest['records']}."
    if compare_database:
        counts = _db_counts(kind, month, manifest)
        if counts["records"] != records or counts["messages"] != messages:
            return (f"The database has {counts['records']} records for this month but the file has {records}: "
                    "the month changed after it was archived. Archive it again.")
    return None


def verify(kind: str, month: str, admin: User, request: Request | None = None) -> dict:
    """Read the file back and compare its row counts with the database. Records the result."""
    _validate(kind, month)
    manifest = files.read_manifest(kind, month)
    if manifest is None:
        raise HTTPException(status_code=409, detail=f"{month_label(month)} has not been archived yet.")
    problem = _check_file(kind, month, manifest, compare_database=not manifest.get("deleted_at"))
    manifest.update(verified=problem is None, verified_at=iso(utcnow()) if problem is None else None, verify_error=problem)
    files.write_manifest(kind, month, manifest)
    if problem is None:
        _event(request, admin, "ARCHIVE_VERIFIED", kind, month, True,
               {"file": manifest["file"], "records": manifest["records"], "messages": manifest.get("messages", 0)})
    else:
        _event(request, admin, "ARCHIVE_FAILED", kind, month, False, {"step": "verify", "file": manifest["file"], "reason": problem})
    return get_row(kind, month)


def delete_from_database(kind: str, month: str, admin: User, request: Request | None = None) -> dict:
    """Remove the month's rows from the database. Only for a verified archive (checked again right now)."""
    _validate(kind, month)
    manifest = files.read_manifest(kind, month)
    if manifest is None or not manifest.get("verified"):
        raise HTTPException(status_code=409, detail="Verify the archive first: a month can only be deleted from the "
                                                    "database after its archive is verified.")
    if manifest.get("deleted_at"):
        raise HTTPException(status_code=409, detail=f"{month_label(month)} is already deleted from the database.")
    problem = _check_file(kind, month, manifest, compare_database=True)       # nothing may have changed since
    if problem:
        manifest.update(verified=False, verified_at=None, verify_error=problem)
        files.write_manifest(kind, month, manifest)
        _event(request, admin, "ARCHIVE_FAILED", kind, month, False, {"step": "before delete", "reason": problem})
        raise HTTPException(status_code=409, detail=f"Nothing was deleted. {problem}")
    start, end = files.bounds_of(month, manifest)
    removed = storage().chats.delete_range(start, end) if kind == "chats" else storage().audit.delete_range(start, end)
    manifest.update(deleted_at=iso(utcnow()), deleted_by=admin.username)
    files.write_manifest(kind, month, manifest)
    _event(request, admin, "ARCHIVE_DELETED", kind, month, True,
           {"file": manifest["file"], "records": removed, "messages": manifest.get("messages", 0), "admin": admin.username})
    return get_row(kind, month)


# ------------------------------------------------------------------ CSV (one row per question / event)

def _formula_safe(value) -> str:
    text = "" if value is None else str(value)
    return "'" + text if text[:1] in ("=", "+", "-", "@", "\t", "\r") else text


def _sources_text(sources: list) -> str:
    return "; ".join(f"{s.get('file_name')} p.{s.get('page_number', s.get('page'))}" for s in sources or [])


def csv_rows(kind: str, month: str) -> Iterator[list]:
    """The rows of the month's CSV, read from the archive file (also after the rows left the database).
    Times are written in DISPLAY_TIMEZONE."""
    heading = f"Time ({local_zone_label()})"
    if kind == "chats":
        yield [heading, "Employee no", "Name", "Department", "Chat title", "Question", "Answer", "Searched as",
               "Sources", "Follow-up questions", "Answer found", "Model"]
        for chat in files.read_records("chats", month):
            user, messages = chat["user"], chat["messages"]
            for i, m in enumerate(messages):
                if m["role"] != "user":
                    continue
                reply = messages[i + 1] if i + 1 < len(messages) and messages[i + 1]["role"] == "assistant" else None
                yield [local_text(m["created_at"]), user["employee_no"], user["full_name"], user["department"], chat["title"],
                       m["content"], reply["content"] if reply else "", m.get("search_query") or "",
                       _sources_text(reply["sources"]) if reply else "",
                       " | ".join(reply["followups"]) if reply else "",
                       "" if not reply or reply["answer_found"] is None else ("yes" if reply["answer_found"] else "no"),
                       reply["model"] if reply else ""]
    else:
        yield [heading, "Employee no", "Name", "Department", "Role", "Action", "Target", "Success", "Details", "IP address"]
        for event in files.read_records("audit", month):
            target = f"{event['target_type']} {event['target_id']}".strip() if event.get("target_type") else ""
            details = local_details(event.get("details"))
            yield [local_text(event["event_time"]), event.get("username") or "", event.get("full_name") or "", event.get("department") or "",
                   event.get("user_role") or "", event["action"], target, "yes" if event["success"] else "no",
                   "" if details is None else json.dumps(details, ensure_ascii=False), event.get("ip_address") or ""]


def csv_stream(kind: str, month: str) -> Iterator[str]:
    """CSV text with a byte order mark so that Excel shows Urdu and other scripts correctly."""
    yield "﻿"
    for row in csv_rows(kind, month):
        buffer = io.StringIO()
        csv.writer(buffer).writerow([_formula_safe(c) for c in row])
        yield buffer.getvalue()


# ------------------------------------------------------------------ search and view (read the .gz files directly)

MAX_HITS = 20000


def _in_range(value: str | None, date_from: datetime | None, date_to: datetime | None) -> bool:
    if not value:
        return date_from is None and date_to is None
    moment = datetime.fromisoformat(value.rstrip("Z"))
    return (date_from is None or moment >= date_from) and (date_to is None or moment < date_to)


def _month_overlaps(manifest: dict, date_from: datetime | None, date_to: datetime | None) -> bool:
    start, end = files.bounds_of(manifest["month"], manifest)
    return (date_from is None or end > date_from) and (date_to is None or start < date_to)


def search(kind: str, user: str | None, action: str | None, date_from: datetime | None, date_to: datetime | None,
           page: int, page_size: int) -> dict:
    """Find records in the archive files (nothing is imported into the database). Newest first, then the id, so a record
    never moves between pages. Only the newest page * page_size matches are kept while the files are read."""
    if kind not in files.KINDS:
        raise HTTPException(status_code=422, detail="type must be chats or audit.")
    needle = (user or "").strip().lower()
    keep = page * page_size
    newest: list[tuple] = []          # a heap of (time, id, order read, record): the smallest is dropped first
    total = 0
    truncated = False
    for manifest in sorted(files.manifests(kind), key=lambda m: m["month"], reverse=True):
        month = manifest["month"]
        if not _month_overlaps(manifest, date_from, date_to) or not files.data_path(kind, month).is_file():
            continue
        try:
            for record in files.read_records(kind, month):
                who = record["user"] if kind == "chats" else {"employee_no": record.get("username"), "full_name": record.get("full_name")}
                if needle and needle not in f"{who.get('employee_no') or ''} {who.get('full_name') or ''}".lower():
                    continue
                when = record["updated_at"] if kind == "chats" else record["event_time"]
                if not _in_range(when, date_from, date_to):
                    continue
                if kind == "audit":
                    if action and record["action"] != action.upper():
                        continue
                    number, hit = record["audit_id"], {"month": month, **record}
                else:
                    questions = sum(1 for m in record["messages"] if m["role"] == "user")
                    number = record["session_id"]
                    hit = {"month": month, "session_id": record["session_id"], "title": record["title"],
                           "created_at": record["created_at"], "updated_at": record["updated_at"], "user": record["user"],
                           "questions": questions, "deleted_by_user": record.get("deleted_by_user", False)}
                total += 1
                entry = (when or "", number, total, hit)
                if len(newest) < keep:
                    heapq.heappush(newest, entry)
                else:
                    heapq.heappushpop(newest, entry)
                if total >= MAX_HITS:
                    truncated = True
                    break
        except Exception as exc:
            raise HTTPException(status_code=500, detail=f"The archive {kind}/{month} cannot be read: {exc}")
        if truncated:
            break
    ordered = [entry[-1] for entry in sorted(newest, reverse=True)]
    items = ordered[(page - 1) * page_size:page * page_size]
    if kind == "audit":
        _fill_archived_questions(items)             # only for the rows that are shown
    return {"items": items, "total": total, "page": page, "page_size": page_size, "truncated": truncated}


def _fill_archived_questions(rows: list[dict]) -> None:
    """A CHAT_QUESTION event only refers to the question: show its text (from the database or the archive)."""
    audit_log.add_question_texts(rows)


def view_chat(month: str, session_id: int) -> dict:
    _validate("chats", month)
    if files.read_manifest("chats", month) is None:
        raise HTTPException(status_code=404, detail="No such archive.")
    try:
        for chat in files.read_records("chats", month):
            if chat["session_id"] == session_id:
                return {"month": month, **chat}
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"The archive cannot be read: {exc}")
    raise HTTPException(status_code=404, detail="That chat is not in this archive.")
