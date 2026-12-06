"""Step S1: the idle limit on the server, the session cookie, deactivating / reactivating / deleting users."""
from __future__ import annotations

from datetime import timedelta

import pytest

from backend.core.timeutil import utcnow
from backend.features.auth import sessions, tokens
from backend.storage import storage
from backend.storage.postgres.connection import transaction

COOKIE = tokens.COOKIE_NAME


@pytest.fixture(autouse=True)
def idle_limit(monkeypatch):
    from backend.core.config import settings
    monkeypatch.setattr(settings, "idle_timeout_minutes", 5.0)


@pytest.fixture
def dept(admin):
    return admin.department["department_id"]


def age(client, seconds: int) -> None:
    """Pretend the last activity of this client's session was `seconds` ago."""
    sid = tokens.read_token(client.cookies.get(COOKIE)).session_id
    with transaction() as conn:
        conn.execute("UPDATE login_sessions SET last_activity_at = %s WHERE session_id = %s",
                     (utcnow() - timedelta(seconds=seconds), sid))


def session_count() -> int:
    with transaction() as conn:
        return int(conn.execute("SELECT COUNT(*) FROM login_sessions").fetchone()[0])


# ------------------------------------------------------------------ the idle limit on the server

def test_a_session_idle_for_longer_than_the_limit_gets_401(make_user, login, audit_events):
    client = login(make_user("e1001"))
    assert client.get("/api/auth/me").status_code == 200
    age(client, 5 * 60 + sessions.IDLE_GRACE_SECONDS + 5)
    r = client.get("/api/auth/me")
    assert r.status_code == 401 and "inactivity" in r.json()["detail"]
    assert client.get("/api/auth/me").status_code == 401                 # the session is gone for good
    assert session_count() == 0
    events = audit_events("LOGOUT_IDLE")
    assert len(events) == 1 and events[0]["details"]["by"] == "server"


def test_a_session_inside_the_limit_stays_and_every_request_renews_it(make_user, login):
    client = login(make_user("e1001"))
    age(client, 4 * 60)
    assert client.get("/api/auth/me").status_code == 200                  # 4 minutes of silence: fine, and renewed
    age(client, 4 * 60)
    assert client.get("/api/auth/me").status_code == 200                  # 8 minutes in all, never 5 in a row


def test_the_heartbeat_keeps_a_session_alive_and_a_passive_check_does_not(make_user, login):
    client = login(make_user("e1001"))
    age(client, 4 * 60)
    assert client.post("/api/auth/activity").json() == {"ok": True}
    age(client, 4 * 60)
    assert client.get("/api/auth/me", headers={"X-Passive": "1"}).status_code == 200      # the check itself is fine ...
    age(client, 4 * 60 + 30)
    # ... but it did not renew anything: 4.5 minutes after the last real activity it still passes, 5+ does not
    assert client.get("/api/auth/me", headers={"X-Passive": "1"}).status_code == 200
    age(client, 6 * 60)
    assert client.get("/api/auth/me", headers={"X-Passive": "1"}).status_code == 401


def test_zero_means_no_idle_limit(make_user, login, monkeypatch):
    from backend.core.config import settings
    monkeypatch.setattr(settings, "idle_timeout_minutes", 0.0)
    client = login(make_user("e1001"))
    age(client, 3 * 24 * 3600)
    assert client.get("/api/auth/me").status_code == 200
    me = client.get("/api/auth/me").json()
    assert me["idle_timeout_seconds"] == 0 and me["idle_warning_seconds"] == 0


def test_me_tells_the_browser_the_limit_and_the_warning(make_user, login, monkeypatch):
    client = login(make_user("e1001"))
    me = client.get("/api/auth/me").json()
    assert me["idle_timeout_seconds"] == 300 and me["idle_warning_seconds"] == 60
    from backend.core.config import settings
    monkeypatch.setattr(settings, "idle_timeout_minutes", 0.2)            # a very short limit (12 s) for the browser tests
    me = client.get("/api/auth/me").json()
    assert me["idle_timeout_seconds"] == 12 and me["idle_warning_seconds"] == 6


def test_the_browser_logout_for_idleness_is_its_own_audit_action(make_user, login, audit_events):
    client = login(make_user("e1001"))
    assert client.post("/api/auth/logout?reason=idle").status_code == 200
    assert client.get("/api/auth/me").status_code == 401
    events = audit_events("LOGOUT_IDLE")
    assert len(events) == 1 and events[0]["details"]["by"] == "browser"
    assert audit_events("LOGOUT") == []


def test_no_double_audit_when_the_server_ended_the_session_first(make_user, login, audit_events):
    client = login(make_user("e1001"))
    age(client, 3600)
    assert client.get("/api/auth/me").status_code == 401
    client.post("/api/auth/logout?reason=idle")
    assert len(audit_events("LOGOUT_IDLE")) == 1


def test_a_manual_logout_ends_the_session_on_the_server(make_user, login, audit_events):
    client = login(make_user("e1001"))
    token = client.cookies.get(COOKIE)
    assert client.post("/api/auth/logout").status_code == 200
    assert session_count() == 0
    from fastapi.testclient import TestClient
    from backend.main import app
    again = TestClient(app, cookies={COOKIE: token})                      # the old cookie no longer works
    assert again.get("/api/auth/me").status_code == 401
    assert len(audit_events("LOGOUT")) == 1


def test_two_logins_are_two_sessions_and_logging_out_one_leaves_the_other(make_user, login):
    person = make_user("e1001")
    one, two = login(person), login(person)
    assert session_count() == 2
    one.post("/api/auth/logout")
    assert two.get("/api/auth/me").status_code == 200


def test_a_token_of_another_users_session_is_refused(make_user, login, app):
    from fastapi.testclient import TestClient
    one, other = make_user("e1001"), make_user("e1002")
    sid = sessions.start(one.user.user_id)
    forged = tokens.create_token(other.user.user_id, "e1002", session_id=sid)
    assert TestClient(app, cookies={COOKIE: forged}).get("/api/auth/me").status_code == 401


def test_changing_the_password_ends_every_session(make_user, login):
    person = make_user("e1001")
    one, two = login(person), login(person)
    r = one.post("/api/auth/change-password", json={"current_password": person.password, "new_password": "Another-Pass-2468"})
    assert r.status_code == 200
    assert two.get("/api/auth/me").status_code == 401 and session_count() == 0


# ------------------------------------------------------------------ the cookie

def test_the_login_cookie_is_a_session_cookie_without_a_persistent_expiry(make_user, anon):
    person = make_user("e1001")
    r = anon.post("/api/auth/login", json={"username": "e1001", "password": person.password})
    cookie = r.headers["set-cookie"].lower()
    assert "max-age" not in cookie and "expires" not in cookie           # gone when the browser is closed
    assert "httponly" in cookie and "path=/" in cookie
    # the token inside still has its absolute end (TOKEN_HOURS)
    data = tokens.read_token(anon.cookies.get(COOKIE))
    assert data is not None and data.session_id


def test_the_limited_password_change_login_is_a_session_cookie_too(make_user, anon):
    person = make_user("e1001", must_change=True)
    r = anon.post("/api/auth/login", json={"username": "e1001", "password": person.password})
    assert "max-age" not in r.headers["set-cookie"].lower() and "expires" not in r.headers["set-cookie"].lower()


# ------------------------------------------------------------------ deactivate / reactivate

def test_deactivating_logs_the_person_out_at_the_next_request_and_blocks_login(admin_client, make_user, login, anon, audit_events):
    person = make_user("e1001")
    client = login(person)
    uid = person.user.user_id
    assert admin_client.post(f"/api/users/{uid}/disable").json()["user"]["status"] == "disabled"
    assert client.get("/api/auth/me").status_code == 401
    assert session_count() == 1                                           # only the administrator's own session is left
    assert anon.post("/api/auth/login", json={"username": "e1001", "password": person.password}).status_code == 403
    assert admin_client.post(f"/api/users/{uid}/enable").json()["user"]["status"] == "active"
    assert anon.post("/api/auth/login", json={"username": "e1001", "password": person.password}).status_code == 200
    assert len(audit_events("USER_DISABLED")) == 1 and len(audit_events("USER_ENABLED")) == 1


def test_a_deactivated_user_keeps_chats_and_uploads(admin_client, make_user, login):
    person = make_user("e1001")
    storage().chats.create_session(person.user.user_id, "A chat", utcnow())
    admin_client.post(f"/api/users/{person.user.user_id}/disable")
    assert storage().users.history(person.user.user_id, "e1001")["chats"] == 1
    assert admin_client.get(f"/api/users/{person.user.user_id}").json()["user"]["status"] == "disabled"


# ------------------------------------------------------------------ delete

def test_a_user_with_no_history_can_be_deleted_and_it_is_audited(admin_client, make_user, audit_events):
    person = make_user("e1001")
    uid = person.user.user_id
    info = admin_client.get(f"/api/users/{uid}").json()
    assert info["can_delete"] is True and not any(info["history"].values())
    assert admin_client.delete(f"/api/users/{uid}").json() == {"deleted": True}
    assert admin_client.get(f"/api/users/{uid}").status_code == 404
    events = audit_events("USER_DELETED")
    assert len(events) == 1 and events[0]["success"] and events[0]["details"]["employee_no"] == "e1001"


def test_a_user_created_through_the_api_can_be_deleted_if_nothing_else_happened(admin_client, dept):
    r = admin_client.post("/api/users", json={"employee_no": "e2001", "first_name": "A", "last_name": "B",
                                              "department_id": dept, "designation": "X"})
    uid = r.json()["user"]["user_id"]
    assert admin_client.get(f"/api/users/{uid}").json()["can_delete"] is True
    assert admin_client.delete(f"/api/users/{uid}").status_code == 200


def test_the_audit_log_is_never_deleted_with_a_user(admin_client, make_user, audit_events):
    person = make_user("e1001")
    uid = person.user.user_id
    admin_client.post(f"/api/users/{uid}/reset-password")                  # something was done to the user ...
    assert admin_client.get(f"/api/users/{uid}").json()["can_delete"] is False       # ... so it is history
    before = len(audit_events())
    assert admin_client.delete(f"/api/users/{uid}").status_code == 409
    assert len(audit_events()) >= before                                   # nothing removed (the refusal is added)


@pytest.mark.parametrize("what", ["login", "chat", "grant", "created", "reset"])
def test_a_user_with_history_is_not_deleted_and_is_told_to_deactivate(admin_client, admin, make_user, login, what, audit_events):
    person = make_user("e1001")
    uid = person.user.user_id
    if what == "login":
        login(person)
    elif what == "chat":
        storage().chats.create_session(uid, "A chat", utcnow())
    elif what == "grant":
        r = admin_client.post(f"/api/users/{uid}/permissions", json={
            "valid_from": (utcnow() - timedelta(days=1)).isoformat() + "Z",
            "valid_until": (utcnow() + timedelta(days=1)).isoformat() + "Z", "reason": "x"})
        assert r.status_code in (200, 201), r.text
    elif what == "created":
        from backend.features.auth import passwords
        from backend.features.users import service as users
        users.create_user("e3001", "A", "B", person.department["department_id"], "X", passwords.hash_password("UserPass12345"),
                          created_by=uid)
    else:
        admin_client.post(f"/api/users/{uid}/reset-password")
    r = admin_client.delete(f"/api/users/{uid}")
    assert r.status_code == 409 and "Deactivate" in r.json()["detail"]
    assert admin_client.get(f"/api/users/{uid}").status_code == 200
    assert audit_events("USER_DELETED")[0]["success"] is False


def test_an_upload_is_history(admin_client, make_user, index_text):
    person = make_user("e1001")
    index_text("note.txt", "Wear a helmet on site at all times. " * 20, owner="e1001")
    info = admin_client.get(f"/api/users/{person.user.user_id}").json()
    assert info["history"]["uploads"] == 1 and info["can_delete"] is False
    assert admin_client.delete(f"/api/users/{person.user.user_id}").status_code == 409


def test_nobody_deletes_themselves_or_the_last_admin(admin_client, admin, make_user):
    assert admin_client.delete(f"/api/users/{admin.user.user_id}").status_code == 400
    other = make_user("admin2", role="ADMIN", password="AdminPass22222", department="Management")
    assert admin_client.delete(f"/api/users/{other.user.user_id}").status_code == 200   # a second admin without history: allowed


def test_only_administrators_delete_users(user_client, make_user, anon):
    person = make_user("e1002")
    assert user_client.delete(f"/api/users/{person.user.user_id}").status_code == 403
    assert anon.delete(f"/api/users/{person.user.user_id}").status_code == 401
    assert user_client.post("/api/auth/activity").status_code == 200


def test_deleting_removes_the_users_session_rows(admin_client, make_user):
    person = make_user("e1001")
    sessions.start(person.user.user_id)
    assert session_count() == 2                                            # the administrator's and this one
    admin_client.delete(f"/api/users/{person.user.user_id}")
    assert session_count() == 1
