"""The audit log: writing events, filters, CSV export, retention."""
from __future__ import annotations

import csv
import io
from datetime import timedelta
from types import SimpleNamespace

import pytest

from backend.core.timeutil import utcnow
from backend.features.audit import service as audit_log
from backend.features.audit.service import audit
from backend.storage import storage


def test_an_event_keeps_who_what_and_details(make_user, audit_events):
    person = make_user("e1001")
    audit(None, person.user, "DOC_UPLOAD", "DOCUMENT", 42, True, {"file_name": "ünï.pdf", "n": 3})
    row = audit_events("DOC_UPLOAD")[0]
    assert (row["username"], row["user_role"], row["user_id"]) == ("e1001", "USER", person.user.user_id)
    assert (row["target_type"], row["target_id"], row["success"]) == ("DOCUMENT", "42", True)
    assert row["details"] == {"file_name": "ünï.pdf", "n": 3}              # JSON, Unicode intact
    assert row["full_name"] == "Sara Khan" and row["department"] == "Ops"
    assert row["event_time"].endswith("Z")


def test_the_request_gives_the_client_address(app, admin_client, audit_events):
    admin_client.post("/api/auth/logout")
    row = audit_events("LOGOUT")[0]
    assert row["ip_address"] == "testclient" and row["user_agent"]


@pytest.mark.parametrize("trust,header,expected", [(False, "9.9.9.9, 8.8.8.8", "1.2.3.4"), (True, "9.9.9.9, 8.8.8.8", "9.9.9.9")])
def test_forwarded_address_is_used_only_when_trusted(monkeypatch, trust, header, expected):
    monkeypatch.setattr(audit_log.settings, "trust_proxy_headers", trust)
    request = SimpleNamespace(client=SimpleNamespace(host="1.2.3.4"), headers={"x-forwarded-for": header, "user-agent": "ua/1"})
    assert audit_log.client_info(request) == (expected, "ua/1")
    assert audit_log.client_info(None) == (None, None)


def test_long_values_are_cut_to_fit(audit_events):
    audit(None, None, "X" * 80, "T", "9" * 150, False, None, actor_name="n" * 150)
    row = audit_events()[0]
    assert len(row["action"]) == 50 and len(row["target_id"]) == 100 and len(row["username"]) == 100
    assert row["success"] is False and row["details"] is None


def test_a_failing_audit_write_never_breaks_the_action(monkeypatch, capsys):
    def broken(row):
        raise RuntimeError("database down")
    monkeypatch.setattr(storage().audit, "write", broken)
    audit(None, None, "LOGIN")                                              # must not raise
    assert "could not write LOGIN" in capsys.readouterr().out


def test_audit_actions_include_the_new_ones():
    assert {"SPEECH_TRANSCRIBE", "STORAGE_WARNING", "PERMISSION_EXPIRED", "DOC_REINDEX"} <= set(audit_log.ACTIONS)


# ------------------------------------------------------------------ reading with filters

@pytest.fixture
def events(make_user):
    a, b = make_user("e1001", department="Operations"), make_user("e1002", department="Safety", first="Omar", last="Zafar")
    audit(None, a.user, "LOGIN")
    audit(None, a.user, "DOC_UPLOAD", "DOCUMENT", 1, True, {"file_name": "a.pdf"})
    audit(None, b.user, "LOGIN_FAILED", "USER", b.user.user_id, False, {"reason": "bad_credentials"})
    audit(None, b.user, "CHAT_QUESTION", "CHAT", None, True, {"question": "q?"})
    return a, b


def test_filters_by_user_action_success_and_department(admin_client, events):
    a, b = events
    get = lambda query: admin_client.get("/api/audit?" + query).json()
    assert get("user=e100")["total"] == 4 and get("user=E1002")["total"] == 2
    assert {e["username"] for e in get("action=login")["items"]} == {"admin1", "e1001"}            # not case sensitive
    assert get("action=NOT_REAL").get("detail") and admin_client.get("/api/audit?action=NOT_REAL").status_code == 422
    assert get("success=false")["total"] == 1 and get("success=true")["total"] == 4      # (the admin logged in too)
    assert get(f"department_id={b.department['department_id']}")["total"] == 2
    page = get("page=2&page_size=10")
    assert page["total"] == 5 and page["items"] == [] and page["page"] == 2            # (more pages: test_paging.py)
    times = [e["event_time"] for e in get("page_size=10")["items"]]
    assert times == sorted(times, reverse=True)                                                   # newest first


def test_date_filters_include_the_whole_last_day(admin_client, events):
    today = utcnow().strftime("%Y-%m-%d")
    tomorrow = (utcnow() + timedelta(days=1)).strftime("%Y-%m-%d")
    get = lambda query: admin_client.get("/api/audit?" + query).json()["total"]
    assert get(f"date_from={today}&date_to={today}") == 5              # a date alone means up to the end of that day
    assert get(f"date_from={tomorrow}") == 0
    assert get("date_to=2000-01-01") == 0
    assert get(f"date_from=2000-01-01&date_to={tomorrow}") == 5


def test_only_administrators_read_the_audit_log(user_client):
    assert user_client.get("/api/audit").status_code == 403
    assert user_client.get("/api/audit/export").status_code == 403


# ------------------------------------------------------------------ CSV export

def parse_csv(response):
    return list(csv.reader(io.StringIO(response.text)))


def test_csv_export_has_a_header_and_every_matching_row(admin_client, events):
    r = admin_client.get("/api/audit/export")
    assert r.status_code == 200 and r.headers["content-type"].startswith("text/csv")
    assert "attachment" in r.headers["content-disposition"] and ".csv" in r.headers["content-disposition"]
    rows = parse_csv(r)
    assert rows[0] == ["audit_id", "event_time", "username", "full_name", "department", "user_role", "action",
                       "target_type", "target_id", "success", "ip_address", "user_agent", "details"]
    assert len(rows) - 1 == admin_client.get("/api/audit?page_size=500").json()["total"]
    filtered = parse_csv(admin_client.get("/api/audit/export?action=LOGIN_FAILED"))
    assert len(filtered) == 2 and filtered[1][6] == "LOGIN_FAILED" and "bad_credentials" in filtered[1][12]
    assert admin_client.get("/api/audit/export?action=NOPE").status_code == 422


def test_csv_export_protects_spreadsheets_from_formulas(admin_client):
    for name in ("=SUM(A1:A9)", "+1+1", "-2", "@cmd"):
        audit(None, None, "LOGIN", None, None, True, None, actor_name=name)
    users = [row[2] for row in parse_csv(admin_client.get("/api/audit/export"))[1:]]
    assert sorted(u for u in users if u != "admin1") == sorted(["'=SUM(A1:A9)", "'+1+1", "'-2", "'@cmd"])


def test_csv_export_streams_many_rows(admin_client):
    for i in range(60):
        audit(None, None, "LOGIN", None, None, True, {"i": i}, actor_name=f"user{i}")
    assert len(parse_csv(admin_client.get("/api/audit/export"))) == 62      # header + 60 + the admin's login


# ------------------------------------------------------------------ retention

def test_the_daily_job_never_deletes_old_audit_rows(monkeypatch, audit_events):
    from backend.features.system import maintenance
    now = utcnow()
    monkeypatch.setattr(audit_log, "utcnow", lambda: now - timedelta(days=900))
    audit(None, None, "LOGIN", actor_name="very-old")
    monkeypatch.setattr(audit_log, "utcnow", lambda: now)
    monkeypatch.setattr(maintenance.user_files, "remove_expired_uploads", lambda: 0)
    maintenance.run_once()
    assert [e["username"] for e in audit_events()] == ["very-old"]         # only the admin's archive flow removes rows
    assert not hasattr(audit_log, "delete_older_than")


def test_the_daily_job_runs_every_step_even_when_one_fails(monkeypatch, capsys):
    from backend.features.system import maintenance
    ran = []
    monkeypatch.setattr(maintenance.permissions_service, "log_expired_grants", lambda: ran.append("permissions") or 0)
    monkeypatch.setattr(maintenance.user_files, "remove_expired_uploads", lambda: (_ for _ in ()).throw(RuntimeError("boom")))
    monkeypatch.setattr(maintenance, "check_storage", lambda: ran.append("storage") or 0)
    maintenance.run_once()
    out = capsys.readouterr().out
    assert ran == ["permissions", "storage"]                               # the failing step did not stop the others
    assert "expired uploads failed: boom" in out
