"""Departments, and the temporary permission MANAGE_KNOWLEDGE (grant, revoke, expiry)."""
from __future__ import annotations

from datetime import timedelta

import pytest

from backend.core.timeutil import utcnow
from backend.features.permissions import service as permissions


def iso(moment):
    return moment.isoformat() + "Z"


# ------------------------------------------------------------------ departments

def test_department_create_rename_deactivate_and_list(admin_client, make_user):
    r = admin_client.post("/api/departments", json={"name": "  Safety  "})
    assert r.status_code == 201 and r.json()["name"] == "Safety" and r.json()["is_active"] is True
    dept_id = r.json()["department_id"]
    make_user("e1001", department="Safety")
    listed = {d["name"]: d for d in admin_client.get("/api/departments").json()}
    assert listed["Safety"]["user_count"] == 1
    assert admin_client.patch(f"/api/departments/{dept_id}", json={"name": "Safety & Health"}).json()["name"] == "Safety & Health"
    assert admin_client.patch(f"/api/departments/{dept_id}", json={"is_active": False}).json()["is_active"] is False
    names = [d["name"] for d in admin_client.get("/api/departments").json()]
    assert names == sorted(names)                                     # listed by name


def test_department_names_are_unique_in_any_case(admin_client):
    admin_client.post("/api/departments", json={"name": "Maintenance"})
    dup = admin_client.post("/api/departments", json={"name": "MAINTENANCE"})
    assert dup.status_code == 409 and "already exists" in dup.json()["detail"]
    other = admin_client.post("/api/departments", json={"name": "Stores"}).json()["department_id"]
    assert admin_client.patch(f"/api/departments/{other}", json={"name": "maintenance"}).status_code == 409
    assert admin_client.patch(f"/api/departments/{other}", json={"name": "Stores"}).status_code == 200   # its own name is fine


@pytest.mark.parametrize("body", [{"name": ""}, {"name": "   "}])
def test_department_name_cannot_be_empty(admin_client, body):
    assert admin_client.post("/api/departments", json=body).status_code == 422


def test_department_edit_missing_and_forbidden(admin_client, make_user, login):
    assert admin_client.patch("/api/departments/9999", json={"name": "X"}).status_code == 404
    d = admin_client.post("/api/departments", json={"name": "Ops"}).json()["department_id"]
    assert admin_client.patch(f"/api/departments/{d}", json={"name": " "}).status_code == 422
    user = login(make_user("e1001"))
    assert user.get("/api/departments").status_code == 403
    assert user.post("/api/departments", json={"name": "Hack"}).status_code == 403


# ------------------------------------------------------------------ granting

@pytest.fixture
def person(make_user):
    return make_user("e1001")


def grant(admin_client, person, days=2, **body):
    return admin_client.post(f"/api/users/{person.user.user_id}/permissions",
                             json={"valid_until": iso(utcnow() + timedelta(days=days)), **body})


def test_grant_gives_upload_rights_for_a_limited_time(admin_client, person, login, audit_events):
    client = login(person)
    assert client.get("/api/auth/me").json()["can_manage_knowledge"] is False
    r = grant(admin_client, person, reason="  monthly update  ")
    assert r.status_code == 201
    g = r.json()["grant"]
    assert g["state"] == "active" and g["reason"] == "monthly update" and g["permission"] == "MANAGE_KNOWLEDGE"
    me = client.get("/api/auth/me").json()
    assert me["can_manage_knowledge"] is True and me["knowledge_grant"]["grant_id"] == g["grant_id"]
    listed = admin_client.get(f"/api/users/{person.user.user_id}/permissions").json()["items"]
    assert [x["grant_id"] for x in listed] == [g["grant_id"]] and listed[0]["granted_by_name"] == "Amina Rahman"
    users = admin_client.get("/api/users").json()["items"]
    assert [u for u in users if u["employee_no"] == "e1001"][0]["knowledge_permission_until"]
    event = audit_events("PERMISSION_GRANTED")[0]
    assert event["details"]["user_id"] == person.user.user_id and event["details"]["reason"] == "monthly update"


@pytest.mark.parametrize("days,message", [(-1, "future"), (900, "at most")])
def test_grant_rules(admin_client, person, days, message):
    extra = {"valid_from": iso(utcnow() - timedelta(days=5))} if days < 0 else {}   # a grant that already ended
    r = grant(admin_client, person, days=days, **extra)
    assert r.status_code == 422 and message in r.json()["detail"]


def test_grant_needs_valid_until_after_valid_from(admin_client, person):
    r = grant(admin_client, person, days=2, valid_from=iso(utcnow() + timedelta(days=5)))
    assert r.status_code == 422 and "after valid_from" in r.json()["detail"]


def test_administrators_and_disabled_users_cannot_be_granted(admin_client, admin, person):
    r = admin_client.post(f"/api/users/{admin.user.user_id}/permissions", json={"valid_until": iso(utcnow() + timedelta(days=2))})
    assert r.status_code == 400 and "always have" in r.json()["detail"]
    admin_client.post(f"/api/users/{person.user.user_id}/disable")
    assert grant(admin_client, person).status_code == 400
    assert admin_client.post("/api/users/9999/permissions", json={"valid_until": iso(utcnow() + timedelta(days=2))}).status_code == 404


def test_an_upcoming_grant_is_not_active_yet(admin_client, person, login):
    r = grant(admin_client, person, days=5, valid_from=iso(utcnow() + timedelta(days=2)))
    assert r.json()["grant"]["state"] == "upcoming"
    assert login(person).get("/api/auth/me").json()["can_manage_knowledge"] is False


# ------------------------------------------------------------------ revoking and expiring

def test_revoke_ends_the_permission_at_once(admin_client, person, login, audit_events):
    client = login(person)
    grant_id = grant(admin_client, person).json()["grant"]["grant_id"]
    assert client.get("/api/auth/me").json()["can_manage_knowledge"] is True
    r = admin_client.post(f"/api/permissions/{grant_id}/revoke")
    assert r.status_code == 200 and r.json()["grant"]["state"] == "revoked" and r.json()["grant"]["revoked_by"]
    assert client.get("/api/auth/me").json()["can_manage_knowledge"] is False
    assert admin_client.post(f"/api/permissions/{grant_id}/revoke").status_code == 409      # already revoked
    assert admin_client.post("/api/permissions/9999/revoke").status_code == 404
    assert len(audit_events("PERMISSION_REVOKED")) == 1


def test_an_expired_grant_gives_nothing_and_is_reported_once(make_user, admin, person, login, audit_events, monkeypatch):
    now = utcnow()
    expired = permissions.create_grant(person.user.user_id, admin.user.user_id, now - timedelta(days=3), now - timedelta(days=1), "old")
    assert permissions.get_grant(expired["grant_id"])["state"] == "expired"
    assert permissions.active_grant(person.user.user_id) is None
    assert login(person).get("/api/auth/me").json()["can_manage_knowledge"] is False

    assert permissions.log_expired_grants() == 1                                          # the daily job step
    event = audit_events("PERMISSION_EXPIRED")[0]
    assert event["target_id"] == str(expired["grant_id"]) and event["details"]["user_id"] == person.user.user_id
    assert permissions.log_expired_grants() == 0                                          # never twice for the same grant


def test_a_grant_that_runs_out_while_the_server_runs(admin_client, person, login, monkeypatch):
    client = login(person)
    grant(admin_client, person, days=1)
    assert client.get("/api/auth/me").json()["can_manage_knowledge"] is True
    later = utcnow() + timedelta(days=2)
    monkeypatch.setattr("backend.features.permissions.service.utcnow", lambda: later)     # two days pass
    assert client.get("/api/auth/me").json()["can_manage_knowledge"] is False


def test_a_revoked_grant_is_not_reported_as_expired(admin_client, person, admin, audit_events):
    now = utcnow()
    g = permissions.create_grant(person.user.user_id, admin.user.user_id, now - timedelta(days=3), now - timedelta(days=1), None)
    permissions.revoke_grant(g["grant_id"], admin.user.user_id)
    assert permissions.log_expired_grants() == 0


def test_the_grant_that_ends_last_is_the_active_one(person, admin):
    now = utcnow()
    short = permissions.create_grant(person.user.user_id, admin.user.user_id, now - timedelta(hours=1), now + timedelta(days=1), "a")
    long = permissions.create_grant(person.user.user_id, admin.user.user_id, now - timedelta(hours=1), now + timedelta(days=9), "b")
    assert permissions.active_grant(person.user.user_id)["grant_id"] == long["grant_id"]
    assert [g["grant_id"] for g in permissions.list_grants(person.user.user_id)[0]] == [long["grant_id"], short["grant_id"]]


def test_knowledge_endpoints_follow_the_permission(admin_client, person, login, inline_worker):
    client = login(person)
    files = lambda: [("files", ("manual.txt", b"Safety manual text. " * 30, "text/plain"))]
    denied = client.post("/api/documents/upload", files=files())
    assert denied.status_code == 403 and "MANAGE_KNOWLEDGE" in denied.json()["detail"]
    grant_id = grant(admin_client, person).json()["grant"]["grant_id"]
    assert client.post("/api/documents/upload", files=files()).json()["accepted"]
    admin_client.post(f"/api/permissions/{grant_id}/revoke")
    assert client.post("/api/documents/upload", files=files()).status_code == 403


def test_only_administrators_grant_or_revoke(person, login, make_user, admin_client):
    other = login(make_user("e1002"))
    assert other.post(f"/api/users/{person.user.user_id}/permissions", json={"valid_until": iso(utcnow() + timedelta(days=1))}).status_code == 403
    g = grant(admin_client, person).json()["grant"]["grant_id"]
    assert other.post(f"/api/permissions/{g}/revoke").status_code == 403
