"""Monthly archiving: ready months, archive, verify, delete only after verify, no automatic deletion, CSV, search,
the reminder, and the question texts of archived months.

"Today" is fixed to 1 December 2026 with a keep period of 2 months: October and November stay in the database,
September and older are ready. The test data is created by the helper
(tests/make_test_data.py)."""
from __future__ import annotations

import csv
import gzip
import io
import json
from datetime import date

import pytest

import make_test_data

from backend.core.timeutil import local_text
from backend.features.archives import files, service
from backend.features.system import maintenance

DEC_1 = date(2026, 12, 1)


@pytest.fixture(autouse=True)
def december(monkeypatch):
    monkeypatch.setattr(service, "today", lambda: DEC_1)


@pytest.fixture
def people(make_user):
    return [make_user("e1001", first="Sara", last="Khan", department="Ops"),
            make_user("e1002", first="Bilal", last="Ahmed", department="Stores")]


@pytest.fixture
def old_data(people, admin):
    """Two ready months (2026-09 and 2026-08): chats and activity records for two users."""
    return make_test_data.make(months=2, chats_per_user=2, events=6, user_numbers=["e1001", "e1002"])


def in_september(stamp: str) -> bool:
    """Is this stored (UTC) time inside September 2026 in Pakistan?"""
    return local_text(stamp).startswith("2026-09")


def row_of(client, kind, month):
    return next(r for r in client.get("/api/admin/archives").json()["items"] if r["type"] == kind and r["month"] == month)


def archive(client, kind="chats", month="2026-09"):
    return client.post(f"/api/admin/archives/{kind}/{month}/archive")


# ------------------------------------------------------------------ which months are ready

def test_only_complete_months_older_than_the_keep_period_are_ready():
    assert service.first_kept_month("chats", date(2026, 12, 1)) == "2026-10"
    assert service.first_kept_month("chats", date(2026, 12, 31)) == "2026-10"
    assert service.first_kept_month("chats", date(2027, 1, 1)) == "2026-11"
    assert service.is_ready_month("chats", "2026-09") and not service.is_ready_month("chats", "2026-10")
    assert not service.is_ready_month("chats", "2026-11") and not service.is_ready_month("chats", "2026-12")


def test_chats_and_audit_have_their_own_keep_period(monkeypatch):
    monkeypatch.setattr(service.settings, "audit_keep_months", 4)
    assert service.first_kept_month("chats") == "2026-10" and service.first_kept_month("audit") == "2026-08"


def test_the_list_shows_ready_months_with_their_counts(admin_client, old_data):
    items = admin_client.get("/api/admin/archives").json()["items"]
    assert {(r["type"], r["month"]) for r in items} == {(k, m) for k in ("chats", "audit") for m in ("2026-09", "2026-08")}
    chats = row_of(admin_client, "chats", "2026-09")
    assert chats["status"] == "ready" and chats["records"] == 4 and chats["messages"] == 8 and chats["size_bytes"] is None
    assert row_of(admin_client, "audit", "2026-09")["records"] == 4 + 6          # one event per question + 6 others


def test_recent_months_are_never_listed_or_archived(admin_client, people, old_data):
    assert archive(admin_client, "chats", "2026-10").status_code == 422
    assert archive(admin_client, "audit", "2026-12").status_code == 422
    assert archive(admin_client, "chats", "2026-07").status_code == 409                # ready, but nothing in it
    assert archive(admin_client, "diary", "2026-09").status_code == 404 and archive(admin_client, "chats", "2026-9").status_code == 404


# ------------------------------------------------------------------ archive + verify

def test_archive_writes_complete_records_verifies_and_deletes_nothing(admin_client, old_data, db, audit_events):
    before = (db.count("chat_sessions"), db.count("chat_messages"), db.count("audit_log"))
    r = archive(admin_client)
    assert r.status_code == 200
    row = r.json()
    assert row["status"] == "verified" and row["records"] == 4 and row["messages"] == 8 and row["size_bytes"] > 0
    assert row["created_by"] == "admin1" and row["verify_error"] is None
    assert (db.count("chat_sessions"), db.count("chat_messages"), db.count("audit_log")) == (before[0], before[1], before[2] + 2)
    path = files.data_path("chats", "2026-09")
    assert path.name == "2026-09.jsonl.gz" and path.parent.name == "chats" and path.is_file()
    with gzip.open(path, "rt", encoding="utf-8") as source:
        chats = [json.loads(line) for line in source]
    assert len(chats) == 4
    chat = next(c for c in chats if c["user"]["employee_no"] == "e1001")
    assert chat["user"]["full_name"] == "Sara Khan" and chat["user"]["department"] == "Ops" and chat["title"].startswith("[TEST]")
    question, answer = chat["messages"]
    assert question["role"] == "user" and question["content"] and answer["role"] == "assistant" and answer["content"]
    assert answer["followups"] == ["Who must be told next?", "Where is the form kept?"] and answer["answer_found"] is True
    assert answer["sources"] == [{"doc_id": 1, "chunk_id": 1, "file_name": "safety-manual.pdf", "page_number": chat["messages"][1]["sources"][0]["page_number"]}]
    assert in_september(chat["created_at"]) and in_september(chat["updated_at"])


def test_the_audit_archive_has_the_full_event_details(admin_client, old_data):
    assert archive(admin_client, "audit").status_code == 200
    events = list(files.read_records("audit", "2026-09"))
    assert len(events) == 10 and all(in_september(e["event_time"]) for e in events)
    asked = next(e for e in events if e["action"] == "CHAT_QUESTION")
    assert asked["username"] in ("e1001", "e1002") and asked["full_name"] and asked["department"] and asked["ip_address"] == "127.0.0.1"
    assert asked["details"]["message_id"] and asked["details"]["session_id"] and asked["details"]["question_length"] > 0


def test_the_archive_steps_are_written_to_the_audit_log(admin_client, old_data, audit_events):
    archive(admin_client)
    created, = audit_events("ARCHIVE_CREATED")
    verified, = audit_events("ARCHIVE_VERIFIED")
    assert created["username"] == "admin1" and created["details"]["month"] == "2026-09" and created["details"]["type"] == "chats"
    assert created["details"]["file"] == "2026-09.jsonl.gz" and created["details"]["records"] == 4 and created["details"]["messages"] == 8
    assert verified["details"]["records"] == 4 and verified["success"] is True
    assert audit_events("ARCHIVE_FAILED") == [] and audit_events("ARCHIVE_DELETED") == []


def test_an_archived_and_verified_month_is_not_archived_twice(admin_client, old_data):
    assert archive(admin_client).status_code == 200
    assert archive(admin_client).status_code == 409


def test_a_damaged_file_fails_the_verification_and_blocks_the_delete(admin_client, old_data, db, audit_events):
    archive(admin_client)
    path = files.data_path("chats", "2026-09")
    path.write_bytes(path.read_bytes()[:-30])                                           # cut the end off
    row = admin_client.post("/api/admin/archives/chats/2026-09/verify").json()
    assert row["status"] == "archived" and row["verify_error"]
    failed = audit_events("ARCHIVE_FAILED")[0]
    assert failed["success"] is False and failed["details"]["step"] == "verify" and failed["details"]["reason"]
    r = admin_client.post("/api/admin/archives/chats/2026-09/delete")
    assert r.status_code == 409 and "Verify" in r.json()["detail"] and db.count("chat_sessions") == 8


def test_the_archiving_again_repairs_a_failed_month(admin_client, old_data):
    archive(admin_client)
    files.data_path("chats", "2026-09").write_bytes(b"not a gzip file")
    assert admin_client.post("/api/admin/archives/chats/2026-09/verify").json()["status"] == "archived"
    assert archive(admin_client).json()["status"] == "verified"


def test_a_failed_write_is_reported_and_leaves_no_half_file(admin_client, old_data, monkeypatch, audit_events):
    monkeypatch.setattr(service.files, "write_records", lambda *a, **k: (_ for _ in ()).throw(OSError("disk full")))
    r = archive(admin_client)
    assert r.status_code == 500 and "disk full" in r.json()["detail"]
    assert audit_events("ARCHIVE_FAILED")[0]["details"]["step"] == "write"
    assert row_of(admin_client, "chats", "2026-09")["status"] == "ready"
    assert not any(files.folder("chats").glob("*")) if files.folder("chats").exists() else True      # no half file


# ------------------------------------------------------------------ delete

def test_delete_is_refused_before_the_month_is_archived(admin_client, old_data, db):
    r = admin_client.post("/api/admin/archives/chats/2026-09/delete")
    assert r.status_code == 409 and db.count("chat_sessions") == 8


def test_delete_removes_only_that_month_after_it_is_verified(admin_client, old_data, db, audit_events):
    archive(admin_client)
    r = admin_client.post("/api/admin/archives/chats/2026-09/delete")
    assert r.status_code == 200 and r.json()["status"] == "deleted" and r.json()["deleted_at"]
    assert db.count("chat_sessions") == 4 and db.count("chat_messages") == 8        # August is untouched
    deleted, = audit_events("ARCHIVE_DELETED")
    assert deleted["username"] == "admin1" and deleted["details"]["records"] == 4 and deleted["details"]["file"] == "2026-09.jsonl.gz"
    assert row_of(admin_client, "chats", "2026-09")["status"] == "deleted"                # still listed, from the file
    assert row_of(admin_client, "chats", "2026-08")["status"] == "ready"
    assert admin_client.post("/api/admin/archives/chats/2026-09/delete").status_code == 409
    assert archive(admin_client).status_code == 409                                         # not archived again


def test_audit_rows_are_deleted_the_same_way(admin_client, old_data, db):
    before = db.count("audit_log")
    assert admin_client.post("/api/admin/archives/audit/2026-09/delete").status_code == 409
    archive(admin_client, "audit")
    assert admin_client.post("/api/admin/archives/audit/2026-09/delete").status_code == 200
    gone = 10
    assert db.count("audit_log") == before + 3 - gone       # + created, verified, deleted events


def test_a_month_that_changed_after_it_was_archived_is_not_deleted(admin_client, old_data, people, db):
    archive(admin_client)
    sid = people[0].user.user_id
    from backend.storage import storage
    from datetime import datetime
    extra = storage().chats.create_session(sid, "[TEST] late chat", datetime(2026, 9, 20, 10, 0))
    storage().chats.add_message(extra, "user", "late question", datetime(2026, 9, 20, 10, 0))
    r = admin_client.post("/api/admin/archives/chats/2026-09/delete")
    assert r.status_code == 409 and "Nothing was deleted" in r.json()["detail"] and db.count("chat_sessions") == 9
    assert row_of(admin_client, "chats", "2026-09")["status"] == "archived"
    assert archive(admin_client).json()["status"] == "verified"                           # archive again, then it can go
    assert admin_client.post("/api/admin/archives/chats/2026-09/delete").status_code == 200


# ------------------------------------------------------------------ nothing is automatic

def test_nothing_is_archived_or_deleted_by_the_daily_job_or_by_opening_pages(admin_client, old_data, db, monkeypatch):
    monkeypatch.setattr(maintenance.user_files, "remove_expired_uploads", lambda: 0)
    counts = (db.count("chat_sessions"), db.count("chat_messages"))
    audit_rows = db.count("audit_log")
    maintenance.run_once()
    for url in ("/api/admin/archives", "/api/admin/archives/reminder", "/api/admin/storage", "/api/audit", "/api/health/db"):
        admin_client.get(url)
    assert (db.count("chat_sessions"), db.count("chat_messages")) == counts
    assert db.count("audit_log") == audit_rows                                       # no archive file, no audit row was removed
    assert not files.folder("chats").exists() and not files.folder("audit").exists()
    assert row_of(admin_client, "chats", "2026-09")["status"] == "ready"


def test_the_old_automatic_cleanup_settings_are_gone():
    from backend.core.config import settings
    assert not hasattr(settings, "chat_retention_days") and not hasattr(settings, "audit_retention_days")
    assert settings.chat_keep_months == 2 and settings.audit_keep_months == 2


# ------------------------------------------------------------------ only administrators

def test_only_administrators_use_the_archives(user_client, anon):
    urls = ["/api/admin/archives", "/api/admin/archives/reminder", "/api/admin/archives/search",
            "/api/admin/archives/chats/2026-09/csv", "/api/admin/archives/chats/2026-09/download", "/api/admin/archives/view/2026-09/1"]
    for url in urls:
        assert user_client.get(url).status_code == 403 and anon.get(url).status_code == 401, url
    for action in ("archive", "verify", "delete"):
        assert user_client.post(f"/api/admin/archives/chats/2026-09/{action}").status_code == 403


# ------------------------------------------------------------------ reminders

def test_the_reminder_lists_ready_months_and_becomes_strong_after_7_days(old_data):
    items = service.reminders(date(2026, 12, 1))
    assert {(r["type"], r["month"]) for r in items} == {(k, m) for k in ("chats", "audit") for m in ("2026-09", "2026-08")}
    september = next(r for r in items if r["month"] == "2026-09" and r["type"] == "chats")
    assert september["label"] == "September 2026" and september["ready_since"] == "2026-12-01" and september["days_waiting"] == 0
    assert september["strong"] is False and september["records"] == 4
    august = next(r for r in items if r["month"] == "2026-08" and r["type"] == "chats")
    assert august["ready_since"] == "2026-11-01" and august["days_waiting"] == 30 and august["strong"] is True
    day6 = [r for r in service.reminders(date(2026, 12, 7)) if r["month"] == "2026-09"]
    day7 = [r for r in service.reminders(date(2026, 12, 8)) if r["month"] == "2026-09"]
    assert all(r["days_waiting"] == 6 and not r["strong"] for r in day6)
    assert all(r["days_waiting"] == 7 and r["strong"] for r in day7)


def test_no_reminder_when_nothing_is_ready_or_everything_is_archived(admin_client, old_data):
    for kind in ("chats", "audit"):
        for month in ("2026-09", "2026-08"):
            archive(admin_client, kind, month)
    assert admin_client.get("/api/admin/archives/reminder").json() == {"items": []}      # archived, so no more reminding


def test_the_reminder_endpoint_for_administrators(admin_client, old_data):
    items = admin_client.get("/api/admin/archives/reminder").json()["items"]
    assert len(items) == 4 and {i["label"] for i in items} == {"September 2026", "August 2026"}


def test_no_reminder_without_old_data(admin_client):
    assert admin_client.get("/api/admin/archives/reminder").json() == {"items": []}


# ------------------------------------------------------------------ downloads

def parse_csv(response) -> list[list[str]]:
    assert response.content.startswith(b"\xef\xbb\xbf")                                 # Excel needs the byte order mark
    return list(csv.reader(io.StringIO(response.content.decode("utf-8-sig"))))


def test_csv_has_one_row_per_question_and_works_in_excel(admin_client, old_data):
    assert admin_client.get("/api/admin/archives/chats/2026-09/csv").status_code == 404      # not archived yet
    archive(admin_client)
    r = admin_client.get("/api/admin/archives/chats/2026-09/csv")
    assert r.status_code == 200 and r.headers["content-type"].startswith("text/csv")
    assert 'filename="chats-2026-09.csv"' in r.headers["content-disposition"]
    rows = parse_csv(r)
    assert rows[0][:6] == ["Time (PKT)", "Employee no", "Name", "Department", "Chat title", "Question"]
    assert len(rows) == 1 + 4                                                           # a header + one row per question
    sara = next(row for row in rows[1:] if row[1] == "e1001")
    assert sara[2] == "Sara Khan" and sara[3] == "Ops" and sara[0].startswith("2026-09") and sara[5] and sara[6]
    assert sara[8].startswith("safety-manual.pdf p.") and "Who must be told next?" in sara[9] and sara[10] == "yes"


def test_csv_of_the_audit_archive_and_csv_after_the_rows_are_deleted(admin_client, old_data):
    archive(admin_client, "audit")
    admin_client.post("/api/admin/archives/audit/2026-09/delete")
    rows = parse_csv(admin_client.get("/api/admin/archives/audit/2026-09/csv"))
    assert rows[0][:6] == ["Time (PKT)", "Employee no", "Name", "Department", "Role", "Action"] and len(rows) == 1 + 10
    assert {r[5] for r in rows[1:]} >= {"CHAT_QUESTION"} and all(r[0].startswith("2026-09") for r in rows[1:])


def test_a_spreadsheet_formula_in_a_question_is_made_harmless(admin_client, old_data, people):
    from datetime import datetime
    from backend.storage import storage
    sid = storage().chats.create_session(people[0].user.user_id, "=HYPERLINK(\"x\")", datetime(2026, 9, 5, 9, 0))
    storage().chats.add_message(sid, "user", "=1+1", datetime(2026, 9, 5, 9, 0))
    archive(admin_client)
    rows = parse_csv(admin_client.get("/api/admin/archives/chats/2026-09/csv"))
    evil = next(r for r in rows if r[5].endswith("=1+1"))
    assert evil[5] == "'=1+1" and evil[4].startswith("'=")


def test_the_full_archive_can_be_downloaded(admin_client, old_data):
    archive(admin_client)
    r = admin_client.get("/api/admin/archives/chats/2026-09/download")
    assert r.status_code == 200 and "chats-2026-09.jsonl.gz" in r.headers["content-disposition"]
    assert len(gzip.decompress(r.content).decode("utf-8").splitlines()) == 4


# ------------------------------------------------------------------ search and view (reads the .gz files)

def test_search_reads_the_archive_files_by_user_action_and_date(admin_client, old_data, db):
    assert admin_client.get("/api/admin/archives/search?type=audit").json()["total"] == 0        # nothing archived yet
    for kind in ("chats", "audit"):
        for month in ("2026-09", "2026-08"):
            archive(admin_client, kind, month)
    for month in ("2026-09", "2026-08"):
        for kind in ("chats", "audit"):
            admin_client.post(f"/api/admin/archives/{kind}/{month}/delete")
    assert db.count("chat_sessions") == 0
    body = admin_client.get("/api/admin/archives/search?type=audit").json()
    assert body["total"] == 20 and body["items"][0]["event_time"] >= body["items"][-1]["event_time"]      # newest first
    assert admin_client.get("/api/admin/archives/search?type=audit&user=e1001").json()["total"] < 20
    only_sara = admin_client.get("/api/admin/archives/search?type=audit&user=sara").json()
    assert only_sara["total"] and all(i["username"] == "e1001" for i in only_sara["items"])
    questions = admin_client.get("/api/admin/archives/search?type=audit&action=chat_question").json()
    assert questions["total"] == 8 and all(i["action"] == "CHAT_QUESTION" for i in questions["items"])
    assert all(i["details"]["question"] for i in questions["items"])                      # the text comes from the chat archive
    sept = admin_client.get("/api/admin/archives/search?type=audit&date_from=2026-08-31T19:00:00Z"        # September in Pakistan
                            "&date_to=2026-09-30T19:00:00Z").json()
    assert sept["total"] == 10 and all(i["month"] == "2026-09" and in_september(i["event_time"]) for i in sept["items"])
    assert admin_client.get("/api/admin/archives/search?type=audit&date_from=2026-10-01").json()["total"] == 0
    page = admin_client.get("/api/admin/archives/search?type=audit&page=2&page_size=10").json()
    assert len(page["items"]) == 10 and page["total"] == 20 and page["page"] == 2
    assert page["items"] == body["items"][10:20]
    assert admin_client.get("/api/admin/archives/search?type=nothing").status_code == 422


def test_search_chats_and_view_an_old_conversation(admin_client, old_data):
    archive(admin_client)
    found = admin_client.get("/api/admin/archives/search?type=chats&user=bilal").json()
    assert found["total"] == 2 and all(c["user"]["employee_no"] == "e1002" and c["questions"] == 1 for c in found["items"])
    chat = admin_client.get(f"/api/admin/archives/view/2026-09/{found['items'][0]['session_id']}").json()
    assert chat["user"]["full_name"] == "Bilal Ahmed" and [m["role"] for m in chat["messages"]] == ["user", "assistant"]
    assert chat["messages"][1]["sources"][0]["file_name"] == "safety-manual.pdf" and chat["messages"][1]["followups"]
    assert admin_client.get("/api/admin/archives/view/2026-09/999999").status_code == 404
    assert admin_client.get("/api/admin/archives/view/2026-08/1").status_code == 404           # that month is not archived


# ------------------------------------------------------------------ users and the question texts

def test_users_do_not_see_archived_chats_but_administrators_do(admin_client, login, people, old_data):
    from backend.storage import storage
    user_client = login(people[0])
    mine = [c for c in storage().chats.list_sessions(make_user_id("e1001"), 1, 50)[0]]
    assert len(mine) == 4                                                                # old chats are still visible while in the database
    archive(admin_client)
    admin_client.post("/api/admin/archives/chats/2026-09/delete")
    left = user_client.get("/api/chats").json()
    assert left["total"] == 2 and all("2026-08" in c["title"] for c in left["items"])    # September left the database
    gone = next(c for c in mine if "2026-09" in c["title"])
    assert user_client.get(f"/api/chats/{gone['session_id']}").status_code == 404
    assert admin_client.get(f"/api/admin/archives/view/2026-09/{gone['session_id']}").status_code == 200


def make_user_id(employee_no: str) -> int:
    from backend.features.users import service as users
    return users.get_with_hash(employee_no)[0].user_id


def test_the_activity_log_finds_the_question_text_in_the_archive(admin_client, old_data, audit_events):
    before = [e for e in audit_events("CHAT_QUESTION") if e["details"].get("test")]
    assert len(before) == 8 and all(e["details"]["question"] for e in before)             # read from chat_messages
    archive(admin_client, "chats", "2026-09")
    admin_client.post("/api/admin/archives/chats/2026-09/delete")
    after = [e for e in audit_events("CHAT_QUESTION") if e["details"].get("test")]
    texts = {e["details"]["message_id"]: e["details"].get("question") for e in after}
    september = [e for e in after if e["event_time"].startswith("2026-09")]
    assert len(september) == 4 and all(e["details"]["question"] for e in september)        # now read from the archive file
    assert all(e["details"]["question"] for e in after if e["event_time"].startswith("2026-08")) and len(texts) == 8


def test_a_question_that_is_nowhere_has_no_text_but_the_page_still_works(admin_client, old_data, db):
    db.execute("DELETE FROM chat_sessions WHERE session_id > 0")
    r = admin_client.get("/api/audit?action=CHAT_QUESTION")
    assert r.status_code == 200 and r.json()["total"] == 8 and all("question" not in e["details"] for e in r.json()["items"])


# ------------------------------------------------------------------ the test-data tool

def test_the_test_data_tool_only_makes_ready_months(people):
    made = make_test_data.make(months=3, chats_per_user=1, events=2, user_numbers=["e1001"])
    assert sorted({m for _, m in made}) == ["2026-07", "2026-08", "2026-09"]
    assert made[("chats", "2026-09")] == 1 and made[("audit", "2026-09")] == 1 + 2


def test_the_storage_report_counts_chat_history(admin_client, old_data):
    r = admin_client.get("/api/admin/storage").json()
    chat_part = next(b for b in r["breakdown"] if b["key"] == "CHAT_HISTORY")
    assert chat_part["label"].startswith("Chat history") and chat_part["bytes"] > 0
    assert next(b for b in r["breakdown"] if b["key"] == "AUDIT_LOG")["bytes"] > 0
    assert sum(b["bytes"] for b in r["breakdown"]) == r["used_bytes"]


# ------------------------------------------------------------------ the test-data helper

def test_the_test_data_helper_refuses_a_database_that_is_not_a_test_database(monkeypatch):
    from backend.core.config import settings
    monkeypatch.setattr(settings, "pg_database", "safety_ai")
    monkeypatch.setattr(make_test_data, "transaction", lambda: pytest.fail("the database must not be opened"))
    with pytest.raises(RuntimeError, match="only written into a test_ database"):
        make_test_data.make()
