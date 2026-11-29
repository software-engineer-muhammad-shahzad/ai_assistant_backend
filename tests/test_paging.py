"""Every list that can grow is paged on the server: pages, totals, page sizes, filters, a stable order, permissions.

Each list is filled with 25 rows that all have the SAME time (or the same name), so only a complete sort order keeps a
row from showing up on two pages or on none. 25 rows at 10 per page give a first, a middle and a last page."""
from __future__ import annotations

from datetime import datetime, timedelta
from types import SimpleNamespace

import pytest

from backend.core.timeutil import utcnow
from backend.features.archives import files, service as archives
from backend.features.audit.service import audit
from backend.storage import storage

ROWS = 25
SAME_TIME = "2026-11-01 10:00:00+00"


def add_documents(db, count, owner=None, prefix="doc", status="READY", file_type="txt", chunks=2):
    """Documents written straight into the test database, all with the same upload time."""
    for n in range(count):
        name = f"{prefix}_{n:03}.{file_type}"
        db.execute(
            "INSERT INTO documents (file_name, file_path, file_type, file_hash, source_type, owner_user, status, "
            "page_count, chunk_count, uploaded_at, expires_at) VALUES (%(name)s, %(path)s, %(type)s, %(hash)s, "
            "%(source)s, %(owner)s, %(status)s, 1, %(chunks)s, %(at)s, %(expires)s)",
            {"name": name, "path": f"/files/{owner or 'kb'}/{name}", "type": file_type, "hash": name,
             "source": "USER_UPLOAD" if owner else "KNOWLEDGE", "owner": owner, "status": status, "chunks": chunks,
             "at": SAME_TIME, "expires": utcnow() + timedelta(days=3) if owner else None})


def get(client, url, **params):
    response = client.get(url, params=params)
    assert response.status_code == 200, response.text
    return response.json()


def walk(client, url, key, size=10, **params):
    """Every page of a list. Checks the shape, the sizes and the total on each page; returns the keys in page order."""
    seen, total, page = [], None, 1
    while True:
        body = get(client, url, page=page, page_size=size, **params)
        assert (body["page"], body["page_size"]) == (page, size)
        total = body["total"] if total is None else total
        assert body["total"] == total, "the total must be the same on every page"
        assert len(body["items"]) == max(0, min(size, total - (page - 1) * size))
        if not body["items"]:
            break
        seen += [item[key] for item in body["items"]]
        page += 1
    assert len(seen) == total and len(set(seen)) == total, "no row twice, none missing"
    return seen


# ------------------------------------------------------------------ one list per endpoint, each with ROWS rows

@pytest.fixture
def lists(db, make_user, admin_client, login):
    """name -> (client, url, id field, expected ids in order)."""
    person = make_user("e1001")
    other = make_user("e1002")
    client, uid = login(person), person.user.user_id
    admin_id = get(admin_client, "/api/auth/me")["user"]["user_id"]

    def ids(table, column, where="true"):
        with_db = f"SELECT {column} FROM {table} WHERE {where}"
        from conftest import _test_database
        with _test_database() as conn:
            return [r[0] for r in conn.execute(with_db).fetchall()]

    def build(name):
        if name == "knowledge":
            add_documents(db, ROWS)
            return client, "/api/documents?source_type=KNOWLEDGE", "doc_id", sorted(ids("documents", "doc_id"), reverse=True)
        if name == "my documents":
            add_documents(db, ROWS, owner="e1001")
            add_documents(db, 7, owner="e1002", prefix="theirs")
            mine = ids("documents", "doc_id", "owner_user = 'e1001'")
            return client, "/api/my/documents", "doc_id", sorted(mine, reverse=True)
        if name == "user documents":
            add_documents(db, ROWS, owner="e1001")
            add_documents(db, 7, owner="e1002", prefix="theirs")
            mine = ids("documents", "doc_id", "owner_user = 'e1001'")
            return admin_client, f"/api/users/{uid}/documents", "doc_id", sorted(mine, reverse=True)
        if name in ("search in: knowledge", "search in: my documents"):
            owner = "e1001" if name.endswith("my documents") else None
            add_documents(db, ROWS, owner=owner)
            add_documents(db, 7, owner="e1002", prefix="theirs")
            db.execute("UPDATE documents SET file_name = 'same name.txt' WHERE file_name < 'doc_012'")   # equal names
            where = "owner_user = 'e1001'" if owner else "source_type = 'KNOWLEDGE'"
            from conftest import _test_database
            with _test_database() as conn:
                order = [r[0] for r in conn.execute(
                    f"SELECT doc_id FROM documents WHERE {where} ORDER BY LOWER(file_name), doc_id").fetchall()]
            path = "my-documents" if owner else "knowledge"
            return client, f"/api/chat/sources/{path}", "doc_id", order
        if name == "users":
            for n in range(ROWS - 3):
                make_user(f"p{n:03}", first="Same", last="Name")
            from conftest import _test_database
            with _test_database() as conn:
                order = [r[0] for r in conn.execute(
                    "SELECT user_id FROM app_users ORDER BY last_name, first_name, user_id").fetchall()]
            return admin_client, "/api/users", "user_id", order
        if name in ("activity", "user activity"):
            for n in range(ROWS):
                audit(None, person.user, "DOC_UPLOAD", "DOCUMENT", n, True, {"n": n})
            db.execute("UPDATE audit_log SET event_time = %(t)s", {"t": SAME_TIME})
            if name == "activity":
                order = sorted(ids("audit_log", "audit_id"), reverse=True)
                return admin_client, "/api/audit", "audit_id", order
            order = sorted(ids("audit_log", "audit_id", f"user_id = {uid}"), reverse=True)
            return admin_client, f"/api/users/{uid}/activity", "audit_id", order
        if name == "permissions":
            for n in range(ROWS):
                storage().permissions.insert(uid, "MANAGE_KNOWLEDGE", admin_id, utcnow(), utcnow(),
                                             utcnow() + timedelta(days=1), f"grant {n}")
            storage().permissions.insert(other.user.user_id, "MANAGE_KNOWLEDGE", admin_id, utcnow(), utcnow(),
                                         utcnow() + timedelta(days=1), "theirs")
            order = sorted(ids("user_permissions", "grant_id", f"user_id = {uid}"), reverse=True)
            return admin_client, f"/api/users/{uid}/permissions", "grant_id", order
        if name == "chats":
            when = datetime(2026, 11, 1, 10, 0)
            mine = [storage().chats.create_session(uid, f"chat {n}", when) for n in range(ROWS)]
            for n in range(7):
                storage().chats.create_session(other.user.user_id, f"theirs {n}", when)
            gone = storage().chats.create_session(uid, "deleted", when)
            storage().chats.delete_session(uid, gone)
            return client, "/api/chats", "id", sorted(mine, reverse=True)
        raise AssertionError(name)

    return build


PAGED = ["knowledge", "my documents", "user documents", "search in: knowledge", "search in: my documents", "users",
         "activity", "user activity", "permissions", "chats"]


@pytest.mark.parametrize("name", PAGED)
def test_first_middle_and_last_page_in_a_stable_order(lists, name):
    client, url, key, expected = lists(name)
    url, _, query = url.partition("?")
    params = dict(p.split("=") for p in query.split("&")) if query else {}
    first = get(client, url, page=1, page_size=10, **params)
    middle = get(client, url, page=2, page_size=10, **params)
    last = get(client, url, page=3, page_size=10, **params)
    total = first["total"]
    assert [len(p["items"]) for p in (first, middle)] == [10, 10] and 0 < len(last["items"]) <= 10
    assert total == len(expected)
    got = walk(client, url, key, **params)
    assert got == expected                                       # equal times / names: the id decides, every time
    assert walk(client, url, key, **params) == got
    beyond = get(client, url, page=50, page_size=10, **params)
    assert beyond["items"] == [] and beyond["total"] == total    # past the end is empty, not an error


@pytest.mark.parametrize("name", PAGED)
def test_page_size_has_a_default_and_a_cap(lists, name):
    client, url, key, expected = lists(name)
    url, _, query = url.partition("?")
    params = dict(p.split("=") for p in query.split("&")) if query else {}
    body = get(client, url, **params)
    assert (body["page"], body["page_size"], len(body["items"])) == (1, 20, 20)
    for asked, used in ((1, 10), (10, 10), (11, 20), (25, 50), (50, 50), (100, 100), (101, 100), (1_000_000, 100)):
        body = get(client, url, page_size=asked, **params)
        assert body["page_size"] == used and len(body["items"]) == min(used, body["total"]), asked
    for bad in ({"page": 0}, {"page_size": 0}, {"page": -1}, {"page": 10**12}, {"page_size": "many"}):
        assert client.get(url, params={**params, **bad}).status_code == 422, bad


def test_the_knowledge_base_no_longer_returns_everything_at_once(db, user_client):
    add_documents(db, ROWS)
    body = get(user_client, "/api/documents")
    assert isinstance(body, dict) and len(body["items"]) == 20 and body["total"] == ROWS
    assert len(get(user_client, "/api/documents", page=2)["items"]) == 5


# ------------------------------------------------------------------ filters and search happen before paging

def test_knowledge_filters_and_paging_together(db, user_client):
    add_documents(db, 14, prefix="ladder", file_type="pdf")
    add_documents(db, 12, prefix="crane", file_type="docx")
    add_documents(db, 11, prefix="ladder_photo", file_type="jpg")
    add_documents(db, 3, prefix="ladder_bad", file_type="pdf", status="FAILED")
    url = "/api/documents"
    assert len(walk(user_client, url, "doc_id", q="LADDER")) == 28
    assert len(walk(user_client, url, "doc_id", kind="pdf")) == 17
    assert len(walk(user_client, url, "doc_id", kind="image")) == 11
    assert len(walk(user_client, url, "doc_id", status="failed")) == 3
    second = get(user_client, url, q="ladder", kind="pdf", status="ready", page=2, page_size=10)
    assert second["total"] == 14 and len(second["items"]) == 4
    assert all(i["file_type"] == "pdf" and i["status"] == "READY" and "ladder" in i["file_name"] for i in second["items"])
    assert get(user_client, url, q="%")["total"] == 0 and get(user_client, url, q="r_p")["total"] == 11     # plain characters
    assert user_client.get(url, params={"status": "nonsense"}).status_code == 422
    assert user_client.get(url, params={"kind": "exe"}).status_code == 422


def test_user_filters_and_paging_together(admin_client, make_user):
    for n in range(12):
        make_user(f"w{n:03}", first="Wasim", last=f"Welder{n:02}", department="Workshop")
    for n in range(3):
        make_user(f"s{n:03}", first="Sana", last="Stores", department="Stores")
    first = get(admin_client, "/api/users", search="welder", role="USER", status="active", page_size=10)
    second = get(admin_client, "/api/users", search="welder", role="USER", status="active", page_size=10, page=2)
    assert first["total"] == second["total"] == 12 and (len(first["items"]), len(second["items"])) == (10, 2)
    names = [u["last_name"] for u in first["items"] + second["items"]]
    assert names == [f"Welder{n:02}" for n in range(12)]


def test_audit_filters_and_paging_together(admin_client, make_user, db):
    a, b = make_user("e1001"), make_user("e1002")
    for n in range(23):
        audit(None, a.user, "DOC_UPLOAD", "DOCUMENT", n, n % 2 == 0)
        audit(None, b.user, "LOGIN", None, None, True)
    ids = walk(admin_client, "/api/audit", "audit_id", user="e1001", action="DOC_UPLOAD", success="true")
    assert len(ids) == 12 and ids == sorted(ids, reverse=True)


def test_chat_source_search_and_paging_together(db, user_client, make_user):
    add_documents(db, 13, owner="e1001", prefix="permit")
    add_documents(db, 4, owner="e1001", prefix="other")
    assert len(walk(user_client, "/api/chat/sources/my-documents", "doc_id", q="permit")) == 13


# ------------------------------------------------------------------ nobody sees another person's rows on any page

def test_a_user_never_sees_another_users_files_or_chats_on_any_page(db, make_user, login):
    mine, theirs = make_user("e1001"), make_user("e1002")
    client = login(mine)
    add_documents(db, 15, owner="e1001", prefix="mine")
    add_documents(db, 35, owner="e1002", prefix="theirs")
    add_documents(db, 12, prefix="kb")
    when = datetime(2026, 11, 1, 10, 0)
    for n in range(15):
        storage().chats.create_session(mine.user.user_id, f"mine {n}", when)
        storage().chats.create_session(theirs.user.user_id, f"theirs {n}", when)
    for url, key, count in (("/api/my/documents", "file_name", 15), ("/api/chat/sources/my-documents", "file_name", 15),
                            ("/api/documents", "file_name", 27), ("/api/chats", "title", 15)):
        for size in (10, 20, 50, 100):
            found = walk(client, url, key, size=size)
            assert len(found) == count and not any(value.startswith("theirs") for value in found), (url, size)
    assert get(client, "/api/documents", q="theirs")["total"] == 0
    assert get(client, "/api/documents", source_type="USER_UPLOAD")["total"] == 15
    assert get(client, "/api/chat/sources/my-documents", q="theirs")["total"] == 0


def test_the_admin_lists_stay_closed_to_users_on_every_page(user_client, make_user):
    uid = make_user("e1002").user.user_id
    for url in ("/api/users", "/api/audit", f"/api/users/{uid}/activity", f"/api/users/{uid}/documents",
                f"/api/users/{uid}/permissions", "/api/admin/archives/search"):
        for page in (1, 2):
            assert user_client.get(url, params={"page": page, "page_size": 10}).status_code == 403, url


def test_paged_lists_need_a_login(anon):
    for url in ("/api/documents", "/api/documents/summary", "/api/my/documents", "/api/my/documents/summary",
                "/api/chats", "/api/chat/sources/knowledge"):
        assert anon.get(url, params={"page": 2}).status_code == 401, url


# ------------------------------------------------------------------ the numbers above a document list

def test_the_knowledge_summary_counts_every_document_and_reports_watched_files(db, user_client):
    add_documents(db, 23, prefix="ready", chunks=3)
    add_documents(db, 2, prefix="bad", status="FAILED", chunks=0)
    add_documents(db, 1, prefix="waiting", status="PENDING", chunks=0)
    add_documents(db, 4, owner="e1001", prefix="private")                      # not part of the knowledge base
    body = get(user_client, "/api/documents/summary")
    assert body == {"total": 26, "chunks": 69, "failed": 2, "active": 1, "active_names": ["waiting_000.txt"], "watched": []}
    watched = get(user_client, "/api/documents/summary", watch=["bad_000.txt", "ready_001.txt", "gone.txt", "private_000.txt"])
    assert [(w["file_name"], w["status"]) for w in watched["watched"]] == [("bad_000.txt", "FAILED"), ("ready_001.txt", "READY")]


def test_the_summary_of_my_documents_is_only_mine(db, user_client):
    add_documents(db, 22, owner="e1001", prefix="mine")
    add_documents(db, 1, owner="e1001", prefix="busy", status="PROCESSING")
    add_documents(db, 9, owner="e1002", prefix="theirs", status="PENDING")
    body = get(user_client, "/api/my/documents/summary", watch=["theirs_000.txt", "mine_000.txt"])
    assert (body["total"], body["active"], body["active_names"]) == (23, 1, ["busy_000.txt"])
    assert [w["file_name"] for w in body["watched"]] == ["mine_000.txt"]


# ------------------------------------------------------------------ the archive search (reads the archive files)

def test_the_archive_search_pages_in_a_stable_order_and_looks_up_only_the_shown_rows(admin_client, make_user, db, monkeypatch):
    person = make_user("e1001")
    month = files.add_months(archives.first_kept_month("audit"), -1)
    for n in range(ROWS):
        audit(None, person.user, "CHAT_QUESTION", "CHAT", None, True, {"n": n})
    db.execute("UPDATE audit_log SET event_time = %(t)s WHERE action = 'CHAT_QUESTION'", {"t": f"{month}-05 09:00:00+00"})
    assert admin_client.post(f"/api/admin/archives/audit/{month}/archive").status_code == 200
    looked_up = []
    monkeypatch.setattr(archives, "_fill_archived_questions", lambda rows: looked_up.append(len(rows)))
    url, params = "/api/admin/archives/search", {"type": "audit", "action": "CHAT_QUESTION"}
    ids = walk(admin_client, url, "audit_id", **params)
    assert len(ids) == ROWS and ids == sorted(ids, reverse=True)
    assert looked_up == [10, 10, 5, 0]
    body = get(admin_client, url, page_size=500, **params)
    assert body["page_size"] == 100 and body["truncated"] is False
    monkeypatch.setattr(archives, "MAX_HITS", 12)                    # the search stops at its limit and says so
    body = get(admin_client, url, page_size=10, page=2, **params)
    assert body["truncated"] is True and body["total"] == 12 and len(body["items"]) == 2
