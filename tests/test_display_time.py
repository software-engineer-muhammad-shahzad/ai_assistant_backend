"""DISPLAY_TIMEZONE (Pakistan): archive months are Pakistan calendar months, CSV exports show Pakistan time.

The database keeps UTC. September 2026 in Pakistan runs from 31 August 19:00 UTC to 30 September 19:00 UTC.
"Today" is 1 December 2026 with a keep period of 2 months, so September and older are ready to archive."""
from __future__ import annotations

import csv
import io
import json
import os
import subprocess
import sys
from datetime import date, datetime
from pathlib import Path

import pytest

from backend.core import timeutil
from backend.core.timeutil import local_text
from backend.features.archives import files, service
from backend.features.audit.service import audit
from backend.storage import storage

ROOT = Path(__file__).resolve().parents[2]

# name -> (stored UTC time, the month it belongs to in Pakistan)
EDGES = {
    "last second of August": (datetime(2026, 8, 31, 18, 59, 59), "2026-08"),      # 31 Aug 23:59:59 PKT
    "first moment of September": (datetime(2026, 8, 31, 19, 0, 0), "2026-09"),    # 1 Sep 00:00:00
    "half past midnight on the 1st": (datetime(2026, 8, 31, 19, 30), "2026-09"),  # 1 Sep 00:30
    "half past eleven on the last day": (datetime(2026, 9, 30, 18, 30), "2026-09"),   # 30 Sep 23:30
    "first moment of October": (datetime(2026, 9, 30, 19, 0, 0), "2026-10"),      # 1 Oct 00:00
}


def names_of(month: str) -> set[str]:
    return {name for name, (_, m) in EDGES.items() if m == month}


@pytest.fixture
def december(monkeypatch):
    monkeypatch.setattr(service, "today", lambda: date(2026, 12, 1))


@pytest.fixture
def edge_rows(make_user, db, december):
    """One chat (with a question and an answer) and one audit event at each edge, named after it."""
    person = make_user("e1001")
    for name, (when, _) in EDGES.items():
        session = storage().chats.create_session(person.user.user_id, name, when)
        storage().chats.add_message(session, "user", name, when)
        storage().chats.add_message(session, "assistant", "answer", when)
        audit(None, person.user, "DOC_REINDEX", "DOCUMENT", name, True, {"file_name": name})
        db.execute("UPDATE audit_log SET event_time = %(t)s WHERE target_id = %(n)s",
                   {"t": when.isoformat() + "+00:00", "n": name})
    return person


def column(db_sql: str) -> set:
    from conftest import _test_database
    with _test_database() as conn:
        return {row[0] for row in conn.execute(db_sql).fetchall()}


def in_database(kind: str) -> set[str]:
    if kind == "chats":
        return column("SELECT title FROM chat_sessions")
    return column("SELECT target_id FROM audit_log WHERE action = 'DOC_REINDEX'")


def in_file(kind: str, month: str) -> set[str]:
    return {r["title"] if kind == "chats" else r["target_id"] for r in files.read_records(kind, month)
            if kind == "chats" or r["action"] == "DOC_REINDEX"}


def post(client, kind, month, step):
    return client.post(f"/api/admin/archives/{kind}/{month}/{step}")


def parse(response) -> list[list[str]]:
    assert response.status_code == 200, response.text
    return list(csv.reader(io.StringIO(response.content.decode("utf-8-sig"))))


# ------------------------------------------------------------------ the month rule

def test_a_month_is_the_calendar_month_in_pakistan():
    assert files.month_bounds("2026-09") == (datetime(2026, 8, 31, 19), datetime(2026, 9, 30, 19))
    assert files.month_bounds("2026-12") == (datetime(2026, 11, 30, 19), datetime(2026, 12, 31, 19))
    assert files.month_bounds("2027-01")[0] == files.month_bounds("2026-12")[1]            # no gap, no overlap


def test_today_and_the_ready_months_follow_pakistan_midnight(monkeypatch):
    monkeypatch.setattr(timeutil, "utcnow", lambda: datetime(2026, 11, 30, 18, 59))        # 30 Nov 23:59 in Pakistan
    assert service.today() == date(2026, 11, 30) and not service.is_ready_month("chats", "2026-09")
    monkeypatch.setattr(timeutil, "utcnow", lambda: datetime(2026, 11, 30, 19, 0))         # 1 Dec 00:00, still 30 Nov in UTC
    assert service.today() == date(2026, 12, 1) and service.is_ready_month("chats", "2026-09")
    assert service.cutoff("audit") == datetime(2026, 9, 30, 19)


@pytest.mark.parametrize("kind", ["chats", "audit"])
def test_the_ready_months_count_each_edge_in_its_pakistan_month(kind, admin_client, edge_rows):
    rows = {r["month"]: r for r in admin_client.get("/api/admin/archives").json()["items"] if r["type"] == kind}
    assert set(rows) == {"2026-08", "2026-09"}                       # 1 October 00:00 is not ready (October is kept)
    assert rows["2026-08"]["records"] == 1 and rows["2026-09"]["records"] == 3
    reminded = {r["month"]: r["records"] for r in admin_client.get("/api/admin/archives/reminder").json()["items"] if r["type"] == kind}
    assert reminded == {"2026-08": 1, "2026-09": 3}


@pytest.mark.parametrize("kind", ["chats", "audit"])
def test_archive_verify_and_delete_take_exactly_the_same_rows(kind, admin_client, edge_rows):
    everything = in_database(kind)
    assert everything == set(EDGES)
    row = post(admin_client, kind, "2026-09", "archive").json()
    assert row["status"] == "verified" and row["records"] == (3 if kind == "chats" else len(list(files.read_records(kind, "2026-09"))))
    assert in_file(kind, "2026-09") == names_of("2026-09")
    assert post(admin_client, kind, "2026-09", "verify").json()["status"] == "verified"
    assert in_database(kind) == everything                                                 # nothing deleted yet
    assert post(admin_client, kind, "2026-09", "delete").json()["status"] == "deleted"
    assert everything - in_database(kind) == in_file(kind, "2026-09")                      # exactly the rows in the file
    assert in_database(kind) == names_of("2026-08") | names_of("2026-10")
    assert post(admin_client, kind, "2026-08", "archive").json()["status"] == "verified"
    assert in_file(kind, "2026-08") == names_of("2026-08")
    assert post(admin_client, kind, "2026-10", "archive").status_code == 422


def test_the_file_keeps_utc_times_and_the_manifest_says_what_it_covers(admin_client, edge_rows):
    post(admin_client, "audit", "2026-09", "archive")
    stored = {r["target_id"]: r["event_time"] for r in files.read_records("audit", "2026-09") if r["action"] == "DOC_REINDEX"}
    assert stored["half past midnight on the 1st"] == "2026-08-31T19:30:00Z"
    manifest = files.read_manifest("audit", "2026-09")
    assert (manifest["time_zone"], manifest["start_utc"], manifest["end_utc"]) == \
        ("Asia/Karachi", "2026-08-31T19:00:00Z", "2026-09-30T19:00:00Z")


@pytest.mark.parametrize("kind", ["chats", "audit"])
def test_a_later_change_of_the_setting_cannot_move_a_delete_to_other_rows(kind, admin_client, edge_rows, monkeypatch):
    post(admin_client, kind, "2026-09", "archive")
    monkeypatch.setattr(timeutil.settings, "display_timezone", "UTC")
    assert post(admin_client, kind, "2026-09", "delete").json()["status"] == "deleted"
    assert in_database(kind) == names_of("2026-08") | names_of("2026-10")                  # still the Pakistan month


def test_the_archive_search_finds_each_edge_in_its_own_month(admin_client, edge_rows):
    for month in ("2026-08", "2026-09"):
        post(admin_client, "audit", month, "archive")
        post(admin_client, "chats", month, "archive")
    body = admin_client.get("/api/admin/archives/search?type=audit&action=doc_reindex&page_size=100").json()
    assert {i["target_id"]: i["month"] for i in body["items"]} == {n: m for n, (_, m) in EDGES.items() if m < "2026-10"}
    # 1 September in Pakistan, as the screen asks for it
    for kind, key in (("audit", "target_id"), ("chats", "title")):
        found = admin_client.get(f"/api/admin/archives/search?type={kind}&date_from=2026-08-31T19:00:00Z"
                                 "&date_to=2026-09-01T19:00:00Z&page_size=100").json()["items"]
        names = {i[key] for i in found if kind == "chats" or i["action"] == "DOC_REINDEX"}
        assert names == {"first moment of September", "half past midnight on the 1st"}, kind


# ------------------------------------------------------------------ CSV

def test_the_activity_export_shows_pakistan_time(admin_client, edge_rows):
    response = admin_client.get("/api/audit/export?action=DOC_REINDEX")
    rows = parse(response)
    assert rows[0][1] == "Time (PKT)" and "event_time" not in rows[0]
    times = {r[8]: r[1] for r in rows[1:]}
    assert times["half past midnight on the 1st"] == "2026-09-01 00:30:00"
    assert times["half past eleven on the last day"] == "2026-09-30 23:30:00"
    assert times["last second of August"] == "2026-08-31 23:59:59"
    assert times["first moment of October"] == "2026-10-01 00:00:00"


def test_the_export_file_name_and_the_times_in_the_details_are_local(admin_client, monkeypatch):
    monkeypatch.setattr("backend.features.audit.router.utcnow", lambda: datetime(2026, 11, 29, 20, 5, 9))
    audit(None, None, "PERMISSION_GRANTED", "PERMISSION", 1, True,
          {"valid_from": "2026-11-29T09:35:07Z", "valid_until": "2026-11-30T20:00:00.250000Z",
           "reason": "2026-11-29T09:35:07Z"}, actor_name="admin1")
    response = admin_client.get("/api/audit/export?action=PERMISSION_GRANTED")
    assert 'filename="audit_20261130_010509.csv"' in response.headers["content-disposition"]
    details = json.loads(parse(response)[1][12])
    assert details == {"valid_from": "2026-11-29 14:35:07", "valid_until": "2026-12-01 01:00:00",
                       "reason": "2026-11-29T09:35:07Z"}                                    # typed text is not touched


@pytest.mark.parametrize("kind", ["chats", "audit"])
def test_the_archive_downloads_show_pakistan_time(kind, admin_client, edge_rows):
    post(admin_client, kind, "2026-09", "archive")
    rows = parse(admin_client.get(f"/api/admin/archives/{kind}/2026-09/csv"))
    assert rows[0][0] == "Time (PKT)"
    times = {r[0] for r in rows[1:]}
    assert {"2026-09-01 00:00:00", "2026-09-01 00:30:00", "2026-09-30 23:30:00"} <= times
    assert all(t.startswith("2026-09") and len(t) == 19 for t in times)


# ------------------------------------------------------------------ the setting, and the computer's own time zone

def test_the_setting_decides_the_zone(monkeypatch):
    monkeypatch.setattr(timeutil.settings, "display_timezone", "Asia/Kolkata")
    assert local_text("2026-11-29T09:35:07Z") == "2026-11-29 15:05:07" and timeutil.local_zone_label() == "IST"
    assert files.month_bounds("2026-09")[0] == datetime(2026, 8, 31, 18, 30)
    assert local_text(None) == "" and local_text("not a time") == "not a time"


def test_an_unknown_time_zone_stops_the_start():
    env = {**os.environ, "DISPLAY_TIMEZONE": "Asia/Nowhere", "PG_PASSWORD": "x", "JWT_SECRET": "x" * 40}
    result = subprocess.run([sys.executable, "-c", "import backend.core.config"], cwd=ROOT, env=env,
                            capture_output=True, text=True, timeout=60)
    assert result.returncode != 0 and "DISPLAY_TIMEZONE" in result.stderr


PROBE = """
import json, time
from datetime import datetime
from backend.core import timeutil
from backend.features.archives import files, service
timeutil.utcnow = lambda: datetime(2026, 11, 30, 19, 0)
print(json.dumps({"computer": datetime(2026, 6, 1, 12).astimezone().utcoffset().total_seconds(),
                  "bounds": [str(v) for v in files.month_bounds("2026-09")],
                  "text": timeutil.local_text("2026-08-31T19:30:00Z"),
                  "today": str(service.today()), "label": timeutil.local_zone_label()}))
"""


def test_the_computers_own_time_zone_changes_nothing():
    answers = []
    for computer_zone in ("UTC0", "EST5EDT", "JST-9"):
        env = {**os.environ, "TZ": computer_zone, "DISPLAY_TIMEZONE": "Asia/Karachi", "PG_PASSWORD": "x",
               "JWT_SECRET": "x" * 40}
        result = subprocess.run([sys.executable, "-c", PROBE], cwd=ROOT, env=env, capture_output=True, text=True, timeout=60)
        assert result.returncode == 0, result.stderr[-500:]
        answers.append(json.loads(result.stdout.strip().splitlines()[-1]))
    assert len({a.pop("computer") for a in answers}) == 3, "the three runs must really see different computer zones"
    assert answers[0] == answers[1] == answers[2] == {
        "bounds": ["2026-08-31 19:00:00", "2026-09-30 19:00:00"], "text": "2026-09-01 00:30:00",
        "today": "2026-12-01", "label": "PKT"}
