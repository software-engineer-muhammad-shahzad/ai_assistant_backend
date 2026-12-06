"""Login, lockout, forced password change, changing a password, sessions and roles."""
from __future__ import annotations

from datetime import timedelta

import pytest
from fastapi.testclient import TestClient

from backend.core.timeutil import utcnow
from backend.features.auth import passwords, tokens

COOKIE = tokens.COOKIE_NAME


# ------------------------------------------------------------------ login

def test_login_success_sets_a_secure_session_cookie(make_user, anon):
    person = make_user("e1001")
    r = anon.post("/api/auth/login", json={"username": "e1001", "password": person.password})
    assert r.status_code == 200
    body = r.json()
    assert body["password_change_required"] is False
    assert body["user"]["employee_no"] == "e1001" and body["user"]["role"] == "USER"
    assert "password_hash" not in str(body) and "argon2" not in str(body)           # never the hash
    cookie = r.headers["set-cookie"].lower()
    assert COOKIE in cookie and "httponly" in cookie and "samesite=lax" in cookie
    assert anon.get("/api/auth/me").status_code == 200


def test_login_name_is_not_case_sensitive_and_spaces_are_ignored(make_user, anon):
    person = make_user("e1001")
    assert anon.post("/api/auth/login", json={"username": "  E1001 ", "password": person.password}).status_code == 200


def test_wrong_password_and_unknown_user_give_the_same_message(make_user, anon):
    person = make_user("e1001")
    wrong = anon.post("/api/auth/login", json={"username": "e1001", "password": "nope-nope-1"})
    unknown = anon.post("/api/auth/login", json={"username": "nobody", "password": "nope-nope-1"})
    assert wrong.status_code == unknown.status_code == 401
    assert wrong.json()["detail"] == unknown.json()["detail"] == "Wrong employee number or password."


def test_five_wrong_passwords_lock_the_account(make_user, anon, admin_client):
    person = make_user("e1001")
    statuses = [anon.post("/api/auth/login", json={"username": "e1001", "password": f"wrong-pass-{i}"}).status_code
                for i in range(5)]
    assert statuses == [401, 401, 401, 401, 423]                       # the 5th failure locks the account
    locked = anon.post("/api/auth/login", json={"username": "e1001", "password": person.password})
    assert locked.status_code == 423 and "locked" in locked.json()["detail"].lower()
    # an administrator can unlock it
    uid = person.user.user_id
    assert admin_client.post(f"/api/users/{uid}/unlock").status_code == 200
    assert anon.post("/api/auth/login", json={"username": "e1001", "password": person.password}).status_code == 200


def test_a_good_login_resets_the_failed_attempts(make_user, anon):
    person = make_user("e1001")
    for i in range(4):
        anon.post("/api/auth/login", json={"username": "e1001", "password": f"wrong-pass-{i}"})
    assert anon.post("/api/auth/login", json={"username": "e1001", "password": person.password}).status_code == 200
    for i in range(4):                                                 # 4 more failures do not lock: the count restarted
        assert anon.post("/api/auth/login", json={"username": "e1001", "password": f"wrong-pass-{i}"}).status_code == 401


def test_lock_ends_after_the_lock_time(make_user, anon, monkeypatch):
    from backend.features.users import service as users
    person = make_user("e1001")
    for i in range(5):
        anon.post("/api/auth/login", json={"username": "e1001", "password": f"wrong-pass-{i}"})
    assert users.get_by_id(person.user.user_id).is_locked
    real = utcnow()
    monkeypatch.setattr("backend.features.users.models.utcnow", lambda: real + timedelta(minutes=users.LOCK_MINUTES + 1))
    assert not users.get_by_id(person.user.user_id).is_locked


def test_disabled_and_expired_accounts_cannot_log_in(make_user, anon):
    make_user("e1001", password="UserPass12345")
    from backend.features.users import service as users
    users.update_user(users.get_with_hash("e1001")[0].user_id, is_active=False)
    r = anon.post("/api/auth/login", json={"username": "e1001", "password": "UserPass12345"})
    assert r.status_code == 403 and "deactivated" in r.json()["detail"]
    # a wrong password on a disabled account does not reveal that it is disabled
    r = anon.post("/api/auth/login", json={"username": "e1001", "password": "wrong-pass-1"})
    assert r.status_code == 401

    make_user("e1002", password="UserPass12345", expires=utcnow() - timedelta(minutes=1))
    r = anon.post("/api/auth/login", json={"username": "e1002", "password": "UserPass12345"})
    assert r.status_code == 403 and "expired" in r.json()["detail"]


def test_login_audit_events(make_user, anon, audit_events):
    person = make_user("e1001")
    anon.post("/api/auth/login", json={"username": "e1001", "password": person.password})
    anon.post("/api/auth/login", json={"username": "e1001", "password": "wrong-pass-1"})
    anon.post("/api/auth/login", json={"username": "ghost", "password": "wrong-pass-1"})
    actions = [e["action"] for e in audit_events()]
    assert actions.count("LOGIN") == 1 and actions.count("LOGIN_FAILED") == 2
    failed = [e for e in audit_events("LOGIN_FAILED")]
    assert {e["details"]["reason"] for e in failed} == {"bad_credentials"}
    assert {e["username"] for e in failed} == {"e1001", "ghost"}
    for i in range(5):
        anon.post("/api/auth/login", json={"username": "e1001", "password": f"wrong-pass-{i}"})
    assert len(audit_events("ACCOUNT_LOCKED")) == 1


def test_logout_ends_the_session_and_is_recorded(make_user, login, audit_events):
    client = login(make_user("e1001"))
    assert client.post("/api/auth/logout").json() == {"logged_out": True}
    assert client.get("/api/auth/me").status_code == 401
    assert len(audit_events("LOGOUT")) == 1


# ------------------------------------------------------------------ forced password change

def test_forced_password_change_flow(make_user, anon):
    person = make_user("e1001", password="Temp12345pass", must_change=True)
    r = anon.post("/api/auth/login", json={"username": "e1001", "password": "Temp12345pass"})
    assert r.status_code == 200 and r.json()["password_change_required"] is True
    assert "employee_no" not in r.json()["user"]                      # only name and username are shown

    # with this limited login nothing else works
    assert anon.get("/api/auth/me").status_code == 403
    assert anon.get("/api/documents").status_code == 403
    assert anon.post("/api/chat", json={"message": "hello"}).status_code == 403

    bad = anon.post("/api/auth/change-password", json={"current_password": "wrong-wrong-1", "new_password": "NewPass12345"})
    assert bad.status_code == 400 and "current password" in bad.json()["detail"]
    same = anon.post("/api/auth/change-password", json={"current_password": "Temp12345pass", "new_password": "Temp12345pass"})
    assert same.status_code == 422
    weak = anon.post("/api/auth/change-password", json={"current_password": "Temp12345pass", "new_password": "short1"})
    assert weak.status_code == 422 and "at least" in weak.json()["detail"]
    ok = anon.post("/api/auth/change-password", json={"current_password": "Temp12345pass", "new_password": "NewPass12345"})
    assert ok.status_code == 200 and ok.json()["login_required"] is True

    # the limited session ended; the old password is gone; the new one gives a normal login
    assert anon.get("/api/auth/me").status_code == 401
    assert anon.post("/api/auth/login", json={"username": "e1001", "password": "Temp12345pass"}).status_code == 401
    r = anon.post("/api/auth/login", json={"username": "e1001", "password": "NewPass12345"})
    assert r.status_code == 200 and r.json()["password_change_required"] is False
    assert anon.get("/api/auth/me").status_code == 200


def test_change_password_for_a_normal_user_and_sessions_end(make_user, login, anon, audit_events):
    person = make_user("e1001")
    first, second = login(person), login(person)                       # two open sessions
    r = first.post("/api/auth/change-password", json={"current_password": person.password, "new_password": "BrandNew12345"})
    assert r.status_code == 200
    assert second.get("/api/auth/me").status_code == 401               # every older session stops working
    assert anon.post("/api/auth/login", json={"username": "e1001", "password": "BrandNew12345"}).status_code == 200
    assert len(audit_events("PASSWORD_CHANGED")) == 1


def test_wrong_current_password_counts_as_a_failed_login(make_user, login):
    person = make_user("e1001")
    client = login(person)
    for i in range(5):
        r = client.post("/api/auth/change-password", json={"current_password": f"wrong-pass-{i}", "new_password": "NewPass12345"})
    from backend.features.users import service as users
    assert users.get_by_id(person.user.user_id).is_locked              # a stolen session cannot guess the old password


@pytest.mark.parametrize("password,message", [
    ("short1", "at least"), ("a" * 129 + "1", "at most"), ("1234567890123", "letters"),
    ("abcdefghijkl", "numbers"), ("employee0001", "same as the username")])
def test_password_rules_on_change(make_user, login, password, message):
    person = make_user("employee0001", password="OldPass12345")
    r = login(person).post("/api/auth/change-password", json={"current_password": "OldPass12345", "new_password": password})
    assert r.status_code == 422 and message in r.json()["detail"]


# ------------------------------------------------------------------ sessions and roles

def test_protected_routes_need_a_login(anon):
    for method, path in [("get", "/api/auth/me"), ("get", "/api/documents"), ("get", "/api/my/documents"),
                         ("get", "/api/users"), ("get", "/api/audit"), ("post", "/api/chat"), ("get", "/api/search?q=abc"),
                         ("get", "/api/admin/storage"), ("get", "/api/health/db")]:
        assert getattr(anon, method)(path).status_code in (401, 422), path
    assert anon.get("/api/health").status_code == 200                  # the only open route (plus login)


def test_a_forged_or_expired_cookie_is_not_accepted(make_user, app):
    person = make_user("e1001")
    forged = TestClient(app, cookies={COOKIE: "not.a.token"})
    assert forged.get("/api/auth/me").status_code == 401
    from backend.features.auth import sessions
    old = tokens.create_token(person.user.user_id, "e1001", session_id=sessions.start(person.user.user_id))
    assert TestClient(app, cookies={COOKIE: old}).get("/api/auth/me").status_code == 200
    no_session = tokens.create_token(person.user.user_id, "e1001")          # a token that has no login session behind it
    assert TestClient(app, cookies={COOKIE: no_session}).get("/api/auth/me").status_code == 401
    other = tokens.jwt.encode({"sub": str(person.user.user_id), "scope": "full", "iat": 1, "ts": 1.0, "exp": 9999999999},
                              "a-different-secret-key-of-32-characters!!", algorithm="HS256")
    assert TestClient(app, cookies={COOKIE: other}).get("/api/auth/me").status_code == 401


def test_a_session_stops_when_the_user_is_disabled(make_user, login, admin_client):
    person = make_user("e1001")
    client = login(person)
    assert client.get("/api/auth/me").status_code == 200
    admin_client.post(f"/api/users/{person.user.user_id}/disable")
    assert client.get("/api/auth/me").status_code == 401


def test_roles_decide_what_a_person_may_call(make_user, login, admin_client):
    user_client = login(make_user("e1001"))
    for path in ("/api/users", "/api/departments", "/api/audit", "/api/admin/storage", "/api/health/db"):
        assert user_client.get(path).status_code == 403, path
        assert admin_client.get(path).status_code == 200, path
    me_user, me_admin = user_client.get("/api/auth/me").json(), admin_client.get("/api/auth/me").json()
    assert me_user["can_manage_knowledge"] is False and me_user["knowledge_grant"] is None
    assert me_admin["can_manage_knowledge"] is True
    assert set(me_admin["speech"]) >= {"enabled", "stt", "tts", "max_audio_seconds"}


def test_admin_reset_password_ends_the_users_sessions(make_user, login, admin_client):
    person = make_user("e1001")
    client = login(person)
    r = admin_client.post(f"/api/users/{person.user.user_id}/reset-password", json={"password": "Reset12345pw"})
    assert r.status_code == 200 and r.json()["reset"] is True
    assert client.get("/api/auth/me").status_code == 401
    again = TestClient(client.app).post("/api/auth/login", json={"username": "e1001", "password": "Reset12345pw"})
    assert again.json()["password_change_required"] is True            # must choose a new password


# ------------------------------------------------------------------ the small modules

def test_password_hashing_and_generation():
    hashed = passwords.hash_password("Correct12345")
    assert hashed.startswith("$argon2") and passwords.verify_password(hashed, "Correct12345")
    assert not passwords.verify_password(hashed, "Other12345")
    assert not passwords.verify_password(None, "anything")             # unknown user: same work, always False
    generated = passwords.generate_password()
    assert passwords.check_rules(generated) is None and generated != passwords.generate_password()


def test_token_round_trip_scopes_and_failures(monkeypatch):
    token = tokens.create_token(7, "e1001")
    data = tokens.read_token(token)
    assert (data.user_id, data.scope) == (7, tokens.FULL) and data.issued_at > 0
    assert tokens.read_token(tokens.create_token(7, "e1001", tokens.PASSWORD_CHANGE)).scope == tokens.PASSWORD_CHANGE
    assert tokens.read_token("garbage") is None
    assert tokens.read_token(token[:-3] + "xyz") is None                # tampered signature
    monkeypatch.setattr(tokens.settings, "token_hours", -1)
    assert tokens.read_token(tokens.create_token(7, "e1001")) is None   # expired
    assert tokens.lifetime_seconds(tokens.PASSWORD_CHANGE) < 3600
