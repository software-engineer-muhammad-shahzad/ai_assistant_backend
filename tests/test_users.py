"""Users: create, list, edit, disable, unlock, reset password, the last-admin rule, activity."""
from __future__ import annotations

from datetime import timedelta

import pytest

from backend.core.timeutil import utcnow
from backend.features.users import service as users


def new_user(client, employee_no="e2001", **overrides):
    body = {"employee_no": employee_no, "first_name": "Bilal", "last_name": "Abbas", "department_id": None,
            "designation": "Store Keeper", "password": "Temp12345pass", **overrides}
    return client.post("/api/users", json=body)


@pytest.fixture
def dept(admin):
    return admin.department["department_id"]


# ------------------------------------------------------------------ create

def test_create_user_and_the_first_login_forces_a_new_password(admin_client, dept, anon, audit_events):
    r = new_user(admin_client, department_id=dept)
    assert r.status_code == 201
    user = r.json()["user"]
    assert user["employee_no"] == "e2001" and user["username"] == "e2001" and user["role"] == "USER"
    assert user["must_change_password"] is True and user["department"] == "Management" and "temporary_password" not in r.json()
    login = anon.post("/api/auth/login", json={"username": "e2001", "password": "Temp12345pass"})
    assert login.json()["password_change_required"] is True
    event = audit_events("USER_CREATED")[0]
    assert event["details"]["employee_no"] == "e2001" and event["target_id"] == str(user["user_id"])


def test_create_user_without_a_password_returns_a_generated_one_once(admin_client, dept, anon):
    r = new_user(admin_client, department_id=dept, password=None)
    temp = r.json()["temporary_password"]
    assert len(temp) >= 10
    assert anon.post("/api/auth/login", json={"username": "e2001", "password": temp}).status_code == 200
    assert "temporary_password" not in admin_client.get(f"/api/users/{r.json()['user']['user_id']}").text


@pytest.mark.parametrize("overrides,status,text", [
    ({"employee_no": "a b"}, 422, "Employee number"),
    ({"employee_no": "ab"}, 422, ""),
    ({"employee_no": "UPPER-ok1"}, 201, ""),                       # normalised to lower case
    ({"password": "short1"}, 422, "at least"),
    ({"password": "onlyletters"}, 422, "numbers"),
    ({"first_name": "   "}, 422, "first_name"),
    ({"department_id": 9999}, 422, "Unknown department"),
    ({"account_expires_at": "2000-01-01T00:00:00"}, 422, "future"),
])
def test_create_user_validation(admin_client, dept, overrides, status, text):
    body = {"department_id": dept, **overrides}
    r = new_user(admin_client, **body)
    assert r.status_code == status
    if text:
        assert text in str(r.json()["detail"])


def test_duplicate_employee_number_is_refused_in_any_case(admin_client, dept):
    assert new_user(admin_client, department_id=dept).status_code == 201
    again = new_user(admin_client, "E2001", department_id=dept)
    assert again.status_code == 409 and "already exists" in again.json()["detail"]


def test_a_user_in_an_inactive_department_cannot_be_created(admin_client, dept):
    other = admin_client.post("/api/departments", json={"name": "Closed"}).json()["department_id"]
    admin_client.patch(f"/api/departments/{other}", json={"is_active": False})
    r = new_user(admin_client, department_id=other)
    assert r.status_code == 422 and "not active" in r.json()["detail"]


# ------------------------------------------------------------------ list, read

def test_list_filters_search_and_pages(admin_client, make_user):
    a = make_user("e1001", first="Sara", last="Khan", department="Operations")
    make_user("e1002", first="Bilal", last="Abbas", department="Maintenance", designation="Store Keeper")
    make_user("e1003", first="Omar", last="Zafar", department="Operations")
    users.update_user(a.user.user_id, is_active=False)

    def ids(query):
        r = admin_client.get("/api/users" + query)
        assert r.status_code == 200
        return [u["employee_no"] for u in r.json()["items"]]

    assert ids("") == ["admin1", "e1002", "e1001", "e1003"][:0] or sorted(ids("")) == ["admin1", "e1001", "e1002", "e1003"]
    assert ids("?search=bilal") == ["e1002"] and ids("?search=ABBAS") == ["e1002"]
    assert ids("?search=bilal%20abbas") == ["e1002"] and ids("?search=store") == ["e1002"] and ids("?search=e1003") == ["e1003"]
    assert sorted(ids("?role=USER")) == ["e1001", "e1002", "e1003"] and ids("?role=ADMIN") == ["admin1"]
    assert ids("?status=disabled") == ["e1001"] and "e1001" not in ids("?status=active")
    dept_id = a.department["department_id"]
    assert sorted(ids(f"?department_id={dept_id}")) == ["e1001", "e1003"]
    page = admin_client.get("/api/users?page=2&page_size=10").json()
    assert page["total"] == 4 and page["page"] == 2 and page["items"] == []             # (more pages: test_paging.py)
    order = [u["last_name"] for u in admin_client.get("/api/users").json()["items"]]
    assert order == sorted(order)                                     # by last name


def test_status_filters_locked_and_expired(admin_client, make_user, anon):
    make_user("e1001")
    make_user("e1002", expires=utcnow() - timedelta(days=1))
    for i in range(5):
        anon.post("/api/auth/login", json={"username": "e1001", "password": f"wrong-pass-{i}"})
    locked = [u["employee_no"] for u in admin_client.get("/api/users?status=locked").json()["items"]]
    expired = [u["employee_no"] for u in admin_client.get("/api/users?status=expired").json()["items"]]
    assert locked == ["e1001"] and expired == ["e1002"]
    assert admin_client.get("/api/users?status=nonsense").status_code == 422


def test_get_user_shows_counts_and_active_permission(admin_client, make_user, admin, audit_events):
    person = make_user("e1001")
    from backend.features.audit.service import audit
    for _ in range(3):
        audit(None, None, "CHAT_QUESTION", "CHAT", None, True, {"question": "q"}, actor_id=person.user.user_id, actor_name="e1001")
    body = admin_client.get(f"/api/users/{person.user.user_id}").json()
    assert body["question_count"] == 3 and body["upload_count"] == 0 and body["active_permission"] is None
    assert body["user"]["employee_no"] == "e1001" and "password_hash" not in str(body)
    assert admin_client.get("/api/users/987654").status_code == 404


# ------------------------------------------------------------------ edit

def test_edit_profile_role_and_status_write_audit_events(admin_client, make_user, audit_events):
    person = make_user("e1001")
    uid = person.user.user_id
    r = admin_client.patch(f"/api/users/{uid}", json={"first_name": "Sarah", "designation": "Lead", "notes": " note "})
    assert r.status_code == 200 and r.json()["user"]["first_name"] == "Sarah" and r.json()["user"]["notes"] == "note"
    assert set(audit_events("USER_UPDATED")[0]["details"]["fields"]) == {"first_name", "designation", "notes"}
    admin_client.patch(f"/api/users/{uid}", json={"role": "ADMIN"})
    role = audit_events("ROLE_CHANGED")[0]["details"]
    assert (role["from"], role["to"]) == ("USER", "ADMIN")
    admin_client.patch(f"/api/users/{uid}", json={"is_active": False})
    assert len(audit_events("USER_DISABLED")) == 1
    before = len(audit_events())
    admin_client.patch(f"/api/users/{uid}", json={"first_name": "Sarah", "is_active": False})     # nothing changes
    assert len(audit_events()) == before                                                        # ... nothing is recorded


def test_edit_validation_and_account_expiry(admin_client, make_user):
    uid = make_user("e1001").user.user_id
    assert admin_client.patch(f"/api/users/{uid}", json={"first_name": ""}).status_code == 422
    assert admin_client.patch(f"/api/users/{uid}", json={"department_id": None}).status_code == 422
    assert admin_client.patch(f"/api/users/{uid}", json={"department_id": 9999}).status_code == 422
    assert admin_client.patch(f"/api/users/{uid}", json={"role": None}).status_code == 422
    when = (utcnow() + timedelta(days=3)).isoformat()
    assert admin_client.patch(f"/api/users/{uid}", json={"account_expires_at": when}).json()["user"]["account_expires_at"]
    assert admin_client.patch(f"/api/users/{uid}", json={"account_expires_at": None}).json()["user"]["account_expires_at"] is None
    assert admin_client.patch("/api/users/987654", json={"first_name": "X"}).status_code == 404


def test_disable_enable_unlock_and_reset_password(admin_client, make_user, anon, audit_events):
    person = make_user("e1001")
    uid = person.user.user_id
    assert admin_client.post(f"/api/users/{uid}/disable").json()["user"]["status"] == "disabled"
    assert anon.post("/api/auth/login", json={"username": "e1001", "password": person.password}).status_code == 403
    assert admin_client.post(f"/api/users/{uid}/enable").json()["user"]["status"] == "active"
    r = admin_client.post(f"/api/users/{uid}/reset-password")                         # no password given: generated
    temp = r.json()["temporary_password"]
    assert anon.post("/api/auth/login", json={"username": "e1001", "password": temp}).json()["password_change_required"] is True
    assert admin_client.post(f"/api/users/{uid}/reset-password", json={"password": "weak"}).status_code == 422
    assert [len(audit_events(a)) for a in ("USER_DISABLED", "USER_ENABLED", "PASSWORD_RESET")] == [1, 1, 1]
    assert admin_client.post("/api/users/987654/disable").status_code == 404


# ------------------------------------------------------------------ the last-admin rule

def test_nobody_removes_their_own_admin_role(admin_client, admin):
    r = admin_client.patch(f"/api/users/{admin.user.user_id}", json={"role": "USER"})
    assert r.status_code == 400 and "own admin role" in r.json()["detail"]


def test_the_last_active_administrator_cannot_be_disabled(admin_client, admin):
    r = admin_client.post(f"/api/users/{admin.user.user_id}/disable")
    assert r.status_code == 400 and "last active administrator" in r.json()["detail"]
    assert users.get_by_id(admin.user.user_id).is_active


def test_with_another_admin_the_rule_lets_an_admin_be_disabled_or_demoted(admin_client, admin, make_user):
    other = make_user("admin2", role="ADMIN", first="Zed", last="Admin")
    assert users.count_other_active_admins(admin.user.user_id) == 1
    assert admin_client.patch(f"/api/users/{other.user.user_id}", json={"role": "USER"}).status_code == 200
    assert users.count_other_active_admins(admin.user.user_id) == 0
    # now admin1 is the only one again
    assert admin_client.post(f"/api/users/{admin.user.user_id}/disable").status_code == 400


def test_a_disabled_or_expired_admin_does_not_count(admin_client, admin, make_user):
    other = make_user("admin2", role="ADMIN")
    users.update_user(other.user.user_id, account_expires_at=utcnow() - timedelta(minutes=1))
    assert users.count_other_active_admins(admin.user.user_id) == 0
    users.update_user(other.user.user_id, account_expires_at=None, is_active=False)
    assert users.count_other_active_admins(admin.user.user_id) == 0


# ------------------------------------------------------------------ activity and documents

def test_user_activity_lists_what_they_did_and_what_was_done_to_them(admin_client, make_user, login):
    person = make_user("e1001")
    uid = person.user.user_id
    login(person)                                                    # LOGIN by the user
    admin_client.patch(f"/api/users/{uid}", json={"designation": "Lead"})   # USER_UPDATED to the user
    admin_client.post(f"/api/users/{uid}/permissions", json={"valid_until": (utcnow() + timedelta(days=2)).isoformat() + "Z"})
    other = make_user("e1002")
    login(other)                                                     # someone else's activity must not show
    body = admin_client.get(f"/api/users/{uid}/activity").json()
    actions = [e["action"] for e in body["items"]]
    assert {"LOGIN", "USER_UPDATED", "PERMISSION_GRANTED"} <= set(actions)
    assert all(e["username"] != "e1002" for e in body["items"])
    assert body["total"] == len(body["items"]) and body["page"] == 1


def test_user_documents_page_lists_only_that_users_files(admin_client, make_user, index_text):
    person, other = make_user("e1001"), make_user("e1002")
    index_text("mine.txt", "A document of the first user. " * 20, owner="e1001")
    index_text("theirs.txt", "A document of the second user. " * 20, owner="e1002")
    index_text("kb.txt", "A knowledge base document. " * 20)
    body = admin_client.get(f"/api/users/{person.user.user_id}/documents").json()
    assert [d["file_name"] for d in body["items"]] == ["mine.txt"] and body["total"] == 1


def test_only_administrators_manage_users(make_user, login):
    client = login(make_user("e1001"))
    uid = make_user("e1002").user.user_id
    for method, path in [("get", "/api/users"), ("get", f"/api/users/{uid}"), ("post", f"/api/users/{uid}/disable"),
                         ("post", f"/api/users/{uid}/unlock"), ("post", f"/api/users/{uid}/reset-password"),
                         ("get", f"/api/users/{uid}/activity"), ("get", f"/api/users/{uid}/permissions")]:
        assert getattr(client, method)(path).status_code == 403, path
    assert client.post("/api/users", json={}).status_code == 403
