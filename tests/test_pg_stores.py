"""PostgreSQL storage, part 2: users, departments, permissions, the audit log, chat history, the archive flow and the storage monitor.

Most tests switch the WHOLE application to PostgreSQL (the `on_pg` fixture), so the real services and routes (login, users,
grants, audit, chat, archives, status) run against the PostgreSQL stores. They use the throwaway server of
tests/pg_test_server.py (started by conftest.py) and never touch the real safety_ai database."""
from __future__ import annotations

import json
import os
from datetime import date, datetime, timedelta

import pytest

from backend.core.config import settings
from backend.core.timeutil import utcnow
from backend.features.archives import files, make_test_data, service as archives
from backend.features.chat import history
from backend.features.system import storage_usage
from backend.features.users import service as users


@pytest.fixture
def on_pg(pg, monkeypatch):
    """The whole application on PostgreSQL: storage() returns the PostgreSQL stores (as in every test that is not marked oracle26ai)."""
    from backend import storage as storage_module
    from backend.storage.postgres import build_storage
    monkeypatch.setattr(storage_module, "_storage", build_storage())
    monkeypatch.setattr(settings, "db_backend", "postgres")
    return pg


def sql_of(pg, text, params=None):
    return pg.sql(text, params)


# ------------------------------------------------------------------ users: the login flow

def test_users_are_stored_with_their_argon2_hash_and_the_forced_change_flag(on_pg, make_user, anon):
    person = make_user("e1001", password="Temp12345pass", must_change=True, department="Ops")
    row = on_pg.sql("SELECT username, employee_no, password_hash, must_change_password, role, is_active, failed_attempts, "
                    "password_changed_at IS NOT NULL FROM app_users")[0]
    assert row[:2] == ("e1001", "e1001") and row[2].startswith("$argon2") and row[3] is True and row[4:7] == ("USER", True, 0)
    r = anon.post("/api/auth/login", json={"username": "e1001", "password": "Temp12345pass"})
    assert r.status_code == 200 and r.json()["password_change_required"] is True                  # the forced password change
    ok = anon.post("/api/auth/change-password", json={"current_password": "Temp12345pass", "new_password": "NewPass12345"})
    assert ok.status_code == 200
    changed = on_pg.sql("SELECT must_change_password, password_hash FROM app_users")[0]
    assert changed[0] is False and changed[1] != row[2] and changed[1].startswith("$argon2")      # a new hash, flag cleared
    assert users.get_with_hash("e1001")[0].must_change_password is False and person


def test_failed_logins_lock_the_account_and_an_admin_unlocks_it(on_pg, make_user, anon, admin_client):
    person = make_user("e1001", password="Good12345pass")
    for _ in range(users.MAX_FAILED_ATTEMPTS):
        anon.post("/api/auth/login", json={"username": "e1001", "password": "wrong-pass-1"})
    locked_until = users.get_by_id(person.user.user_id).locked_until
    assert locked_until is not None and locked_until.tzinfo is None                                # naive UTC, as with Oracle
    assert on_pg.sql("SELECT failed_attempts FROM app_users WHERE username = 'e1001'") == [(0,)]   # the counter restarts
    assert 14 < (locked_until - utcnow()).total_seconds() / 60 <= users.LOCK_MINUTES
    assert users.get_by_id(person.user.user_id).is_locked
    assert anon.post("/api/auth/login", json={"username": "e1001", "password": "Good12345pass"}).status_code == 423
    assert admin_client.post(f"/api/users/{person.user.user_id}/unlock").status_code == 200
    assert on_pg.sql("SELECT locked_until, failed_attempts FROM app_users WHERE username = 'e1001'")[0] == (None, 0)
    assert anon.post("/api/auth/login", json={"username": "e1001", "password": "Good12345pass"}).status_code == 200
    assert on_pg.sql("SELECT last_login_at IS NOT NULL FROM app_users WHERE username = 'e1001'")[0][0] is True


def test_admin_reset_requires_a_new_password_and_the_old_one_stops_working(on_pg, make_user, login, admin_client, anon):
    person = make_user("e1001", password="OldPass12345")
    client = login(person)
    assert admin_client.post(f"/api/users/{person.user.user_id}/reset-password", json={"password": "Reset12345pw"}).status_code == 200
    assert client.get("/api/auth/me").status_code == 401                                          # its sessions ended
    assert anon.post("/api/auth/login", json={"username": "e1001", "password": "OldPass12345"}).status_code == 401
    assert anon.post("/api/auth/login", json={"username": "e1001", "password": "Reset12345pw"}).json()["password_change_required"] is True
    assert on_pg.sql("SELECT must_change_password FROM app_users WHERE username = 'e1001'") == [(True,)]


def test_the_users_list_filters_pages_and_counts(on_pg, admin_client, make_user, index_text, fake_llm):
    a = make_user("e1001", first="Sara", last="Khan", department="Ops", designation="Operator")
    make_user("e1002", first="Bilal", last="Ahmed", department="Stores", designation="Store keeper")
    make_user("e1003", first="Zara", last="Ali", department="Ops")
    index_text("mine.txt", "my own document text", owner="e1001")
    users.update_user(a.user.user_id, account_expires_at=utcnow() - timedelta(days=1))                 # one expired account
    body = admin_client.get("/api/users?page_size=2").json()
    assert body["total"] == 4 and len(body["items"]) == 2                                          # admin + 3
    assert [u["last_name"] for u in admin_client.get("/api/users").json()["items"]] == sorted(
        u["last_name"] for u in admin_client.get("/api/users").json()["items"])
    assert {u["employee_no"] for u in admin_client.get("/api/users?search=BILAL").json()["items"]} == {"e1002"}
    assert {u["employee_no"] for u in admin_client.get("/api/users?search=store keeper").json()["items"]} == {"e1002"}
    assert admin_client.get("/api/users?status=expired").json()["total"] == 1
    assert admin_client.get("/api/users?status=active").json()["total"] == 3
    assert [u["employee_no"] for u in admin_client.get("/api/users?role=ADMIN").json()["items"]] == ["admin1"]
    ops = admin_client.get(f"/api/users?department_id={a.department['department_id']}").json()
    assert ops["total"] == 2 and all(u["department"] == "Ops" for u in ops["items"])
    sara = next(u for u in admin_client.get("/api/users?search=e1001").json()["items"])
    assert sara["upload_count"] == 1 and sara["question_count"] == 0
    assert admin_client.get(f"/api/users/{a.user.user_id}").json()["upload_count"] == 1


def test_creating_editing_disabling_users_and_the_last_admin_rule(on_pg, admin_client, make_user, admin):
    body = {"first_name": "Noor", "last_name": "Iqbal", "employee_no": "E2001", "department_id": make_user("e1001").department["department_id"],
            "designation": "Fitter", "role": "USER", "password": "Temp12345pass"}
    r = admin_client.post("/api/users", json=body)
    created = r.json()["user"]
    assert r.status_code == 201 and created["employee_no"] == "e2001" and created["must_change_password"] is True
    assert admin_client.post("/api/users", json=body).status_code == 409                          # DuplicateUser from the unique key
    uid = created["user_id"]
    assert admin_client.patch(f"/api/users/{uid}", json={"designation": "Senior fitter", "notes": "night shift"}).status_code == 200
    assert admin_client.post(f"/api/users/{uid}/disable").status_code == 200
    assert on_pg.sql("SELECT is_active, designation FROM app_users WHERE user_id = %s", (uid,)) == [(False, "Senior fitter")]
    assert admin_client.post(f"/api/users/{uid}/enable").status_code == 200 and on_pg.sql("SELECT is_active FROM app_users WHERE user_id = %s", (uid,)) == [(True,)]
    assert users.count_other_active_admins(admin.user.user_id) == 0                               # nobody else is an administrator
    assert admin_client.post(f"/api/users/{admin.user.user_id}/disable").status_code in (400, 409, 422)   # the last admin stays


def test_departments(on_pg, admin_client, make_user):
    r = admin_client.post("/api/departments", json={"name": "  Safety  "})
    assert r.status_code == 201 and r.json()["name"] == "Safety"
    dept = r.json()["department_id"]
    assert admin_client.post("/api/departments", json={"name": "safety"}).status_code == 409        # the same name, any case
    other = admin_client.post("/api/departments", json={"name": "Stores"}).json()["department_id"]
    assert admin_client.patch(f"/api/departments/{other}", json={"name": "Safety"}).status_code == 409
    make_user("e1001", department="Safety")
    assert {d["name"]: d["user_count"] for d in admin_client.get("/api/departments").json()}["Safety"] == 1
    assert admin_client.patch(f"/api/departments/{dept}", json={"is_active": False}).json()["is_active"] is False
    assert on_pg.sql("SELECT is_active FROM departments WHERE name = 'Safety'") == [(False,)]
    names = [d["name"] for d in admin_client.get("/api/departments").json()]
    assert names == sorted(names)


# ------------------------------------------------------------------ permissions: MANAGE_KNOWLEDGE grants

def test_a_time_limited_grant_is_active_then_expires_and_is_logged_once(on_pg, admin_client, make_user, login, audit_events):
    person = make_user("e1001")
    client = login(person)
    now = utcnow()
    assert client.get("/api/auth/me").json()["can_manage_knowledge"] is False
    r = admin_client.post(f"/api/users/{person.user.user_id}/permissions", json={
        "valid_from": (now - timedelta(minutes=1)).isoformat() + "Z", "valid_until": (now + timedelta(days=2)).isoformat() + "Z", "reason": "audit prep"})
    assert r.status_code == 201, r.text
    grant = r.json()["grant"]
    assert client.get("/api/auth/me").json()["can_manage_knowledge"] is True
    assert client.get("/api/auth/me").json()["knowledge_grant"]["valid_until"].endswith("Z")
    listed = admin_client.get(f"/api/users/{person.user.user_id}/permissions").json()["items"]
    assert listed[0]["granted_by_name"] and listed[0]["reason"] == "audit prep" and listed[0]["revoked_at"] is None
    row = on_pg.sql("SELECT granted_by, revoked_at FROM user_permissions")[0]
    assert row[1] is None
    on_pg.sql("UPDATE user_permissions SET valid_from = valid_from - interval '3 days', valid_until = now() - interval '1 minute'")   # it ends
    assert client.get("/api/auth/me").json()["can_manage_knowledge"] is False
    from backend.features.permissions import service as permissions
    assert permissions.log_expired_grants() == 1 and permissions.log_expired_grants() == 0        # logged ONCE
    expired, = audit_events("PERMISSION_EXPIRED")
    assert expired["details"]["user_id"] == person.user.user_id and expired["target_id"] == str(grant["grant_id"]) and row


def test_revoking_a_grant_and_the_period_rules(on_pg, admin_client, make_user, login):
    person = make_user("e1001")
    now = utcnow()
    body = {"valid_from": now.isoformat() + "Z", "valid_until": (now + timedelta(days=1)).isoformat() + "Z"}
    grant = admin_client.post(f"/api/users/{person.user.user_id}/permissions", json=body).json()["grant"]
    assert admin_client.post(f"/api/permissions/{grant['grant_id']}/revoke").status_code == 200
    assert on_pg.sql("SELECT revoked_at IS NOT NULL, revoked_by FROM user_permissions")[0][0] is True
    assert login(person).get("/api/auth/me").json()["can_manage_knowledge"] is False
    for bad in ({"valid_from": body["valid_until"], "valid_until": body["valid_from"]},
                {"valid_from": body["valid_from"], "valid_until": (now - timedelta(days=1)).isoformat() + "Z"},
                {"valid_from": body["valid_from"], "valid_until": (now + timedelta(days=9999)).isoformat() + "Z"}):
        assert admin_client.post(f"/api/users/{person.user.user_id}/permissions", json=bad).status_code == 422
    from psycopg import errors
    with pytest.raises(errors.CheckViolation):                                                     # the table's own CHECK (valid_until > valid_from)
        on_pg.sql("INSERT INTO user_permissions (user_id, permission, granted_by, valid_from, valid_until) "
                  "SELECT user_id, 'MANAGE_KNOWLEDGE', user_id, now(), now() - interval '1 day' FROM app_users LIMIT 1")


# ------------------------------------------------------------------ the audit log

def test_audit_events_keep_their_details_as_jsonb(on_pg, audit_events):
    from backend.features.audit.service import audit
    audit(None, None, "LOGIN", "USER", 7, True, {"nested": {"a": [1, 2, {"b": "قواعد"}]}, "flag": True, "n": 1.5}, actor_name="e1001")
    audit(None, None, "LOGIN_FAILED", None, None, False, None, actor_name="e1002")
    stored = on_pg.sql("SELECT details, jsonb_typeof(details), success, event_time FROM audit_log ORDER BY audit_id")
    assert stored[0][0] == {"nested": {"a": [1, 2, {"b": "قواعد"}]}, "flag": True, "n": 1.5} and stored[0][1] == "object"
    assert stored[1][0] is None and stored[1][2] is False
    rows = audit_events()
    assert rows[1]["details"]["nested"]["a"][2]["b"] == "قواعد" and rows[0]["details"] is None and rows[1]["success"] is True
    assert rows[1]["event_time"].endswith("Z") and "+" not in rows[1]["event_time"]                 # naive UTC text, as with Oracle


def test_the_activity_page_filters_and_pages(on_pg, admin_client, make_user):
    from backend.features.audit.service import audit
    a = make_user("e1001", department="Ops")
    b = make_user("e1002", department="Stores")
    base = utcnow() - timedelta(days=3)
    for i in range(25):
        who, user_row = (a, "e1001") if i % 2 == 0 else (b, "e1002")
        audit(None, None, "CHAT_QUESTION" if i % 3 == 0 else "LOGIN", "CHAT", None, i % 5 != 0, {"i": i},
              actor_id=who.user.user_id, actor_name=user_row, actor_role="USER")
    on_pg.sql("UPDATE audit_log SET event_time = %s::timestamptz + (audit_id || ' minutes')::interval WHERE username IN ('e1001', 'e1002')", (base,))
    everything = admin_client.get("/api/audit?page_size=10").json()
    assert everything["total"] >= 25 and len(everything["items"]) == 10
    stamps = [e["event_time"] for e in everything["items"]]
    assert stamps == sorted(stamps, reverse=True)                                                  # newest first
    assert admin_client.get("/api/audit?page=2&page_size=10").json()["items"] != everything["items"]
    mine = admin_client.get("/api/audit?user=E1001&page_size=100").json()
    assert mine["total"] == 13 and all(e["username"] == "e1001" for e in mine["items"]) and mine["items"][0]["full_name"] == "Sara Khan"
    assert mine["items"][0]["department"] == "Ops"
    questions = admin_client.get("/api/audit?action=chat_question&page_size=100").json()
    assert questions["total"] == 9 and all(e["action"] == "CHAT_QUESTION" for e in questions["items"])
    assert admin_client.get("/api/audit?success=false&page_size=100").json()["total"] == 5
    assert admin_client.get(f"/api/audit?department_id={b.department['department_id']}&page_size=100").json()["total"] == 12
    day = (base + timedelta(days=0)).date().isoformat()
    inside = admin_client.get(f"/api/audit?date_from={day}&date_to={day}&user=e100&page_size=100").json()
    assert 0 < inside["total"] <= 25 and all(e["event_time"].startswith(day) for e in inside["items"])
    assert admin_client.get("/api/audit?date_from=2999-01-01").json()["total"] == 0
    csv_text = admin_client.get("/api/audit/export?user=e1001").content.decode("utf-8-sig")
    assert csv_text.count("\n") >= 14 and "e1001" in csv_text and "e1002" not in csv_text


def test_involving_a_user_finds_what_was_done_to_them(on_pg, admin_client, make_user):
    person = make_user("e1001")
    now = utcnow()
    admin_client.post(f"/api/users/{person.user.user_id}/permissions",
                      json={"valid_from": now.isoformat() + "Z", "valid_until": (now + timedelta(days=1)).isoformat() + "Z"})
    admin_client.post(f"/api/users/{person.user.user_id}/disable")
    actions = {e["action"] for e in admin_client.get(f"/api/users/{person.user.user_id}/activity").json()["items"]}
    assert {"PERMISSION_GRANTED", "USER_DISABLED"} <= actions                                      # details->>'user_id' and target_id


# ------------------------------------------------------------------ chat history

BODY = "A near miss is an unplanned event that did not cause injury. The corrective action must be recorded. " * 3


def ask(client, message, **extra):
    r = client.post("/api/chat", json={"message": message, **extra})
    assert r.status_code == 200, r.text
    return [json.loads(line) for line in r.text.splitlines() if line.strip()]


def kind(events, name):
    return [e for e in events if e["type"] == name]


def test_a_chat_is_saved_with_sources_followups_and_the_selection(on_pg, user_client, index_text, fake_llm):
    index_text("near_miss.txt", BODY)
    fake_llm.say("Record the corrective action.\n<followups>\nWho signs it?\nWhere is it kept?\n</followups>")
    selection = {"knowledge": {"mode": "all", "doc_ids": []}, "my_uploads": {"mode": "none", "doc_ids": []}, "records": False}
    events = ask(user_client, "near miss corrective action", sources=selection)
    sid = kind(events, "session")[0]["session_id"]
    assert kind(events, "sources")[0]["sources"][0]["file_name"] == "near_miss.txt"
    stored = on_pg.sql("SELECT role, content, used_sources, other_sources, followups, answer_found, model, search_in, jsonb_typeof(used_sources) "
                       "FROM chat_messages ORDER BY message_id")
    assert [r[0] for r in stored] == ["user", "assistant"]
    answer = stored[1]
    assert answer[1] == "Record the corrective action." and answer[4] == ["Who signs it?", "Where is it kept?"] and answer[5] is True
    assert answer[2][0]["file_name"] == "near_miss.txt" and set(answer[2][0]) == {"doc_id", "chunk_id", "file_name", "page_number"}   # references only
    assert answer[3] == [] and answer[8] == "array" and answer[7]["knowledge"]["mode"] == "all" and answer[7]["label"]
    chat = user_client.get(f"/api/chats/{sid}").json()                                             # restored
    assert chat["sources"] == selection and [m["role"] for m in chat["messages"]] == ["user", "assistant"]
    assert chat["messages"][1]["followups"] == ["Who signs it?", "Where is it kept?"] and chat["messages"][1]["sources"][0]["text"]
    assert on_pg.sql("SELECT search_in FROM chat_sessions")[0][0] == selection
    audit = on_pg.sql("SELECT details FROM audit_log WHERE action = 'CHAT_QUESTION'")[0][0]
    assert audit["session_id"] == sid and isinstance(audit["message_id"], int) and audit["question_length"] > 0


def test_rename_delete_list_and_the_history_sent_to_the_model(on_pg, user_client, index_text, fake_llm, make_user, login):
    index_text("near_miss.txt", BODY)
    fake_llm.say("first answer", "second answer")
    sid = kind(ask(user_client, "near miss corrective action"), "session")[0]["session_id"]
    ask(user_client, "near miss corrective action again", session_id=sid)
    sent = "\n".join(m["content"] for m in fake_llm.calls[-1]["messages"])
    assert "first answer" in sent and "near miss corrective action" in sent                          # the last saved messages
    assert user_client.patch(f"/api/chats/{sid}", json={"title": "  Forklift   near miss "}).json()["title"] == "Forklift near miss"
    assert user_client.get("/api/chats").json()["items"][0]["id"] == sid
    other = login(make_user("e1002"))
    assert other.get(f"/api/chats/{sid}").status_code == 404 and other.delete(f"/api/chats/{sid}").status_code == 404   # never anybody else's
    assert user_client.delete(f"/api/chats/{sid}").status_code == 204
    assert user_client.get("/api/chats").json()["total"] == 0
    assert on_pg.sql("SELECT is_deleted FROM chat_sessions") == [(True,)] and on_pg.sql("SELECT count(*) FROM chat_messages") == [(4,)]


def test_chat_attachments_expire_after_chat_attachment_days_and_go_with_the_chat(on_pg, user_client, inline_worker, fake_llm, monkeypatch):
    monkeypatch.setattr(settings, "chat_attachment_days", 2)
    monkeypatch.setattr(settings, "user_upload_days", 9)
    data = ("Calibration certificate CAL-GD-2026-0457. Next calibration due 10 January 2027. " * 6).encode()
    for name, origin in (("cert.txt", "CHAT"), ("tab.txt", "UPLOADS")):
        r = user_client.post(f"/api/my/documents?origin={origin}", files=[("files", (name, data + name.encode(), "text/plain"))])
        assert r.json()["origin"] == origin
    rows = {r[0]: r for r in on_pg.sql("SELECT file_name, origin, status, (expires_at - now()) FROM documents")}
    assert rows["cert.txt"][1:3] == ("CHAT", "READY") and rows["tab.txt"][1] == "UPLOADS"
    assert 1.9 < rows["cert.txt"][3].total_seconds() / 86400 < 2.01 and 8.9 < rows["tab.txt"][3].total_seconds() / 86400 < 9.01
    fake_llm.say("ok")
    sid = kind(ask(user_client, "calibration certificate", attached_file_name="cert.txt"), "session")[0]["session_id"]
    assert on_pg.sql("SELECT chat_session_id FROM documents WHERE file_name = 'cert.txt'") == [(sid,)]
    item = next(d for d in user_client.get("/api/my/documents").json() if d["file_name"] == "cert.txt")
    assert item["chat_session_id"] == sid and item["chat_title"] == "calibration certificate"
    assert user_client.get(f"/api/chats/{sid}/files").json() == {"files": ["cert.txt"]}
    on_pg.sql("UPDATE documents SET expires_at = now() - interval '1 minute' WHERE file_name = 'tab.txt'")
    from backend.features.documents import user_files
    assert user_files.remove_expired_uploads() == 1 and [r[0] for r in on_pg.sql("SELECT file_name FROM documents")] == ["cert.txt"]
    assert user_client.delete(f"/api/chats/{sid}").status_code == 204                                 # the chat takes its file with it
    assert on_pg.sql("SELECT count(*) FROM documents") == [(0,)] and on_pg.sql("SELECT count(*) FROM document_chunks") == [(0,)]


def test_chat_search_runs_on_postgres_and_respects_the_selection(on_pg, user_client, index_text, fake_llm):
    index_text("noise_handbook.txt", "The safety handbook says hearing protection is required where noise exceeds 85 decibels. " * 3)
    index_text("gas_cert.txt", "Calibration certificate CAL-GD-2026-0457 next calibration due 10 January 2027 technician Kamran Aziz. " * 3, owner="e1001")
    index_text("secret.txt", "Calibration certificate private to e1002 next calibration due 1 March 2030. " * 3, owner="e1002")
    mine = on_pg.sql("SELECT doc_id FROM documents WHERE file_name = 'gas_cert.txt'")[0][0]
    fake_llm.say("Due 10 January 2027.")
    selection = {"knowledge": {"mode": "none", "doc_ids": []}, "my_uploads": {"mode": "selected", "doc_ids": [mine]}, "records": False}
    events = ask(user_client, "When is the next calibration due?", sources=selection)
    assert {s["file_name"] for s in kind(events, "sources")[0]["sources"]} == {"gas_cert.txt"} and "secret" not in json.dumps(events)
    code = ask(user_client, "GD4-77213 CAL-GD-2026-0457", sources={**selection, "my_uploads": {"mode": "all", "doc_ids": []}})
    assert "gas_cert.txt" in json.dumps(kind(code, "sources"))                                       # a code is found by the keyword search
    refused = user_client.post("/api/chat", json={"message": "x", "sources": {**selection, "my_uploads": {
        "mode": "selected", "doc_ids": [on_pg.sql("SELECT doc_id FROM documents WHERE file_name = 'secret.txt'")[0][0]]}}})
    assert refused.status_code == 422                                                                # another user's upload


def test_the_health_route_names_the_backend(on_pg, admin_client, index_text):
    index_text("a.txt", "First document text about safety. " * 5)
    body = admin_client.get("/api/health/db").json()
    assert body["backend"] == "postgres" and body["database"] == "connected" and body["documents"] == 1 and body["chunks"] >= 1


# ------------------------------------------------------------------ the archive flow on PostgreSQL

@pytest.fixture
def old_data(on_pg, make_user, admin, monkeypatch):
    monkeypatch.setattr(archives, "today", lambda: date(2026, 12, 1))
    make_user("e1001", first="Sara", last="Khan", department="Ops")
    make_user("e1002", first="Bilal", last="Ahmed", department="Stores")
    return make_test_data.make(months=2, chats_per_user=2, events=6, user_numbers=["e1001", "e1002"])


def shape(value):
    """The structure of a record: keys and value types, not the values."""
    if isinstance(value, dict):
        return {k: shape(v) for k, v in sorted(value.items())}
    if isinstance(value, list):
        return [shape(value[0])] if value else []
    return type(value).__name__


def test_the_archive_round_trip_on_postgres(on_pg, admin_client, old_data, audit_events):
    r = admin_client.post("/api/admin/archives/chats/2026-09/archive")
    assert r.status_code == 200 and r.json()["status"] == "verified" and r.json()["records"] == 4 and r.json()["messages"] == 8
    assert admin_client.post("/api/admin/archives/audit/2026-09/archive").json()["status"] == "verified"
    chats = list(files.read_records("chats", "2026-09"))
    assert len(chats) == 4 and chats[0]["updated_at"].startswith("2026-09") and chats[0]["user"]["department"] in ("Ops", "Stores")
    question, answer = chats[0]["messages"]
    assert answer["sources"][0]["file_name"] == "safety-manual.pdf" and answer["followups"] and answer["answer_found"] is True
    assert files.data_path("chats", "2026-09").name == "2026-09.jsonl.gz"
    assert admin_client.post("/api/admin/archives/chats/2026-09/delete").json()["status"] == "deleted"
    assert on_pg.sql("SELECT count(*) FROM chat_sessions WHERE to_char(updated_at, 'YYYY-MM') = '2026-09'") == [(0,)]
    assert on_pg.sql("SELECT count(*) FROM chat_sessions") == [(4,)] and on_pg.sql("SELECT count(*) FROM chat_messages") == [(8,)]   # August stays
    assert admin_client.post("/api/admin/archives/audit/2026-09/delete").status_code == 200
    assert not on_pg.sql("SELECT 1 FROM audit_log WHERE event_time < '2026-10-01' AND event_time >= '2026-09-01'")
    csv_rows = admin_client.get("/api/admin/archives/chats/2026-09/csv").content.decode("utf-8-sig").splitlines()
    assert len(csv_rows) == 5 and {e["action"] for e in audit_events()} >= {"ARCHIVE_CREATED", "ARCHIVE_VERIFIED", "ARCHIVE_DELETED"}


def test_a_failed_archive_delete_leaves_nothing_half_deleted(on_pg, admin_client, old_data, monkeypatch):
    """The batches of a delete run in ONE transaction: a failure in the last batch brings back the batches before it."""
    from backend.storage.postgres import audit as pg_audit, chats as pg_chats
    admin_client.post("/api/admin/archives/chats/2026-09/archive")
    admin_client.post("/api/admin/archives/audit/2026-09/archive")
    monkeypatch.setattr(pg_chats, "DELETE_BATCH", 1)                                               # one chat per statement
    monkeypatch.setattr(pg_audit, "DELETE_BATCH", 3)
    on_pg.sql("""CREATE FUNCTION pt_refuse_last() RETURNS trigger LANGUAGE plpgsql AS $f$ BEGIN
        IF TG_TABLE_NAME = 'chat_sessions' THEN
            IF OLD.session_id = (SELECT max(session_id) FROM chat_sessions WHERE to_char(updated_at, 'YYYY-MM') = '2026-09')
            THEN RAISE EXCEPTION 'refused by test'; END IF;
        ELSE
            IF OLD.audit_id = (SELECT max(audit_id) FROM audit_log WHERE event_time >= '2026-09-01' AND event_time < '2026-10-01')
            THEN RAISE EXCEPTION 'refused by test'; END IF;
        END IF;
        RETURN OLD; END $f$""")
    on_pg.sql("CREATE TRIGGER pt_refuse_chat BEFORE DELETE ON chat_sessions FOR EACH ROW EXECUTE FUNCTION pt_refuse_last()")
    on_pg.sql("CREATE TRIGGER pt_refuse_audit BEFORE DELETE ON audit_log FOR EACH ROW EXECUTE FUNCTION pt_refuse_last()")
    chats_before = on_pg.sql("SELECT count(*) FROM chat_sessions")[0][0], on_pg.sql("SELECT count(*) FROM chat_messages")[0][0]
    audit_before = on_pg.sql("SELECT count(*) FROM audit_log")[0][0]
    r = admin_client.post("/api/admin/archives/chats/2026-09/delete")
    assert r.status_code == 503 and "refused by test" in r.json()["detail"]
    assert (on_pg.sql("SELECT count(*) FROM chat_sessions")[0][0], on_pg.sql("SELECT count(*) FROM chat_messages")[0][0]) == chats_before
    r = admin_client.post("/api/admin/archives/audit/2026-09/delete")                              # 4 batches, the last one fails
    assert r.status_code == 503 and "refused by test" in r.json()["detail"]
    assert on_pg.sql("SELECT count(*) FROM audit_log")[0][0] == audit_before                       # not a single row went
    assert admin_client.get("/api/admin/archives").json()["items"]                                 # the archive is still verified, not deleted
    on_pg.sql("DROP FUNCTION pt_refuse_last() CASCADE")
    assert admin_client.post("/api/admin/archives/chats/2026-09/delete").status_code == 200        # and it works again afterwards
    assert admin_client.post("/api/admin/archives/audit/2026-09/delete").status_code == 200


def test_delete_in_batches_removes_exactly_the_month(on_pg, old_data, monkeypatch):
    from backend.storage.postgres import audit as pg_audit, chats as pg_chats
    from backend import storage as storage_module
    monkeypatch.setattr(pg_chats, "DELETE_BATCH", 3)
    monkeypatch.setattr(pg_audit, "DELETE_BATCH", 4)
    start, end = files.month_bounds("2026-09")
    store = storage_module.storage()
    assert store.chats.count_range(start, end) == (4, 8) and store.audit.count_range(start, end) == 10
    assert store.chats.delete_range(start, end) == 4 and store.audit.delete_range(start, end) == 10
    assert store.chats.count_range(start, end) == (0, 0) and store.audit.count_range(start, end) == 0
    august = files.month_bounds("2026-08")
    assert store.chats.count_range(*august) == (4, 8) and store.audit.count_range(*august) == 10


@pytest.mark.oracle26ai
def test_the_archive_records_have_the_same_format_as_with_oracle(pg, make_user, monkeypatch):
    """The same data is written with Oracle and with PostgreSQL: the archive records must have the same structure and types."""
    from backend import storage as storage_module
    from backend.storage.postgres import build_storage
    monkeypatch.setattr(archives, "today", lambda: date(2026, 12, 1))

    def record_shapes():
        make_user("e1001", first="Sara", last="Khan", department="Ops")
        make_test_data.make(months=1, chats_per_user=1, events=3, user_numbers=["e1001"])
        chat = next(archives._source_records("chats", "2026-09"))
        event = next(e for e in archives._source_records("audit", "2026-09") if e["action"] == "CHAT_QUESTION")
        return shape(chat), shape(event)
    oracle_chat, oracle_event = record_shapes()                                                    # the application's Oracle scratch tables
    monkeypatch.setattr(storage_module, "_storage", build_storage())
    monkeypatch.setattr(settings, "db_backend", "postgres")
    pg_chat, pg_event = record_shapes()                                                            # the PostgreSQL tables (empty: pg fixture)
    assert pg_chat == oracle_chat, (pg_chat, oracle_chat)
    assert pg_event == oracle_event, (pg_event, oracle_event)
    assert set(pg_chat) == {"session_id", "title", "created_at", "updated_at", "deleted_by_user", "user", "messages"}
    assert set(pg_event) >= {"audit_id", "event_time", "details", "success", "full_name", "department", "user_role"}


# ------------------------------------------------------------------ the storage monitor

def test_the_monitor_reports_the_database_the_tables_and_the_disk(on_pg, index_text, make_user, tmp_path, monkeypatch):
    index_text("a.txt", "Some text for the storage report about ladders. " * 40)
    make_user("e1001")
    from backend import storage as storage_module
    monkeypatch.setattr(settings, "pg_data_dir", str(tmp_path))                    # the test role may not read data_directory
    usage = storage_module.storage().monitor.usage()
    assert usage["backend"] == "postgres" and usage["used_bytes"] > 0
    names = [t["name"] for t in usage["largest_tables"]]
    assert names[0] == "document_chunks" and set(names) >= {"documents", "app_users", "audit_log", "chat_sessions"}   # chunks first
    assert sum(usage["breakdown"].values()) == usage["used_bytes"] and usage["breakdown"]["DOCUMENT_CHUNKS"] > 0 and usage["breakdown"]["TEXT_INDEX"] > 0
    assert set(usage["breakdown"]) == {"DOCUMENTS", "DOCUMENT_CHUNKS", "TEXT_INDEX", "AUDIT_LOG", "CHAT_HISTORY", "OTHER"}
    detail = usage["chunk_detail"]
    assert detail["table_bytes"] > 0 and detail["embedding_index_bytes"] > 0 and detail["text_index_bytes"] > 0
    assert usage["chunk_count"] >= 1 and usage["ready_pages"] >= 1 and {t["name"] for t in usage["other_tables"]} == {"app_users", "departments", "user_permissions"}
    disk = usage["disk"]
    assert disk["available"] is True and disk["total_bytes"] > disk["free_bytes"] > 0 and 0 < disk["free_percent"] < 100
    assert disk["path"] == str(tmp_path) and disk["source"] in ("PG_DATA_DIR", "server")


def test_the_disk_is_reported_as_unknown_when_it_cannot_be_measured(on_pg, monkeypatch):
    from backend import storage as storage_module
    monkeypatch.setattr(settings, "pg_data_dir", "")
    unknown = storage_module.storage().monitor.usage()["disk"]
    assert unknown["available"] is False and "PG_DATA_DIR" in unknown["note"]
    monkeypatch.setattr(settings, "pg_data_dir", r"Z:\no\such\folder")
    assert storage_module.storage().monitor.usage()["disk"]["available"] is False
    monkeypatch.setattr(settings, "pg_host", "db.example.org")
    assert "another computer" in storage_module.storage().monitor.usage()["disk"]["note"]


def test_the_report_has_the_postgres_fields_and_warns_on_low_disk_space(on_pg, admin_client, tmp_path, monkeypatch, audit_events):
    monkeypatch.setattr(settings, "pg_data_dir", str(tmp_path))
    r = admin_client.get("/api/admin/storage")
    assert r.status_code == 200
    j = r.json()
    assert j["backend"] == "postgres" and j["warn_free_percent"] == 15.0 and "limit_gb" not in j and "percent_used" not in j
    assert j["disk"]["available"] is True and j["disk"]["free_gb"] > 0 and j["disk"]["path"] == str(tmp_path)
    assert j["used_mb"] > 0 and [t["name"] for t in j["largest_tables"]][0] == "document_chunks"
    assert {b["key"] for b in j["breakdown"]} == {"DOCUMENTS", "DOCUMENT_CHUNKS", "TEXT_INDEX", "AUDIT_LOG", "CHAT_HISTORY", "OTHER"}
    assert set(j["chunk_detail"]) == {"table_mb", "vector_index_mb", "keyword_index_mb"}
    assert j["warning"] is (j["disk"]["free_percent"] < 15.0)
    monkeypatch.setattr(settings, "pg_disk_warn_free_percent", 99.9)                                # "free space below 99.9%": always true
    low = admin_client.get("/api/admin/storage").json()
    assert low["warning"] is True
    events = audit_events("STORAGE_WARNING")
    assert len(events) == 1 and events[0]["username"] == "system"                                    # once per day
    assert events[0]["details"]["backend"] == "postgres" and events[0]["details"]["disk_free_percent"] == low["disk"]["free_percent"]
    admin_client.get("/api/admin/storage")
    assert len(audit_events("STORAGE_WARNING")) == 1
    monkeypatch.setattr(settings, "pg_disk_warn_free_percent", 0.001)
    assert admin_client.get("/api/admin/storage").json()["warning"] is False
    monkeypatch.setattr(settings, "pg_data_dir", "")
    assert admin_client.get("/api/admin/storage").json()["warning"] is False                         # unknown disk: no false alarm


def test_the_oracle_settings_do_not_apply_to_postgres(on_pg, admin_client, tmp_path, monkeypatch):
    monkeypatch.setattr(settings, "pg_data_dir", str(tmp_path))
    monkeypatch.setattr(settings, "db_storage_warn_percent", 0.0001)                                 # would warn at once on Oracle
    monkeypatch.setattr(settings, "db_storage_limit_gb", 0.001)
    assert admin_client.get("/api/admin/storage").json()["warning"] is False


def test_the_pg_disk_setting_is_checked_at_start_up():
    import subprocess
    import sys
    root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    code = "from backend.core.config import settings as s; print(s.pg_disk_warn_free_percent, repr(s.pg_data_dir))"
    result = subprocess.run([sys.executable, "-c", code], cwd=root, capture_output=True, text=True,
                            env={**os.environ, "PG_DISK_WARN_FREE_PERCENT": "150", "PG_DATA_DIR": ""})
    assert "PG_DISK_WARN_FREE_PERCENT must be above 0" in result.stdout + result.stderr and result.stdout.strip().endswith("15.0 ''")
    default = subprocess.run([sys.executable, "-c", code], cwd=root, capture_output=True, text=True,
                             env={**{k: v for k, v in os.environ.items() if k != "PG_DISK_WARN_FREE_PERCENT"}, "PG_DATA_DIR": ""})
    assert default.stdout.strip().endswith("15.0 ''")
