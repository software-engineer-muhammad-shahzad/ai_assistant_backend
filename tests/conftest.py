"""Shared fixtures of the test suite. Run everything with:   python -m pytest backend/tests -q

How the tests are kept safe and fast
  * The real tables are never used. A scratch schema (tables pt_*) is created for the whole run and dropped at the
    end; every test starts with empty scratch tables.
  * The chat model, the embedding model and the speech models are replaced by fakes (tests/fakes.py).
    A test that really needs them is marked  @pytest.mark.real_models  and runs only with  --real-models.
  * Settings are pinned in an autouse fixture, so the user's .env does not change any result.
"""
from __future__ import annotations

import os
import sys
from pathlib import Path
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[2]          # D:\ai_assitant
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))
os.environ["STARTUP_EXTRACT_FILE"] = ""

import pytest  # noqa: E402
from fastapi.testclient import TestClient  # noqa: E402

import schema  # noqa: E402  (tests/schema.py)
from fakes import FakeEmbedder, FakeLLM  # noqa: E402


def pytest_addoption(parser):
    parser.addoption("--real-models", action="store_true", default=False,
                     help="also run the tests that need the real Ollama models (slow)")


def pytest_collection_modifyitems(config, items):
    if config.getoption("--real-models") or os.environ.get("RUN_REAL_MODELS") == "1":
        return
    skip = pytest.mark.skip(reason="needs the real models: run with --real-models")
    for item in items:
        if "real_models" in item.keywords:
            item.add_marker(skip)


# ------------------------------------------------------------------ the scratch database

TABLE_NAMES = {"USERS": "pt_app_users", "DEPARTMENTS": "pt_departments", "GRANTS": "pt_user_permissions",
               "AUDIT": "pt_audit_log", "DOCUMENTS": "pt_documents", "CHUNKS": "pt_document_chunks",
               "CHAT_SESSIONS": "pt_chat_sessions", "CHAT_MESSAGES": "pt_chat_messages"}


@pytest.fixture(scope="session", autouse=True)
def scratch_db():
    """Create the pt_* tables, point the storage layer at them, drop them at the end."""
    from backend.storage.oracle import tables as T
    from backend.storage.oracle.connection import get_connection

    try:
        conn = get_connection()
    except Exception as exc:  # pragma: no cover
        pytest.exit(f"Oracle is not reachable ({exc}). The tests need it for their scratch tables pt_*.", returncode=2)
    saved = {name: getattr(T, name) for name in TABLE_NAMES}
    try:
        schema.create_scratch_schema(conn)
    finally:
        conn.close()
    for name, value in TABLE_NAMES.items():
        setattr(T, name, value)
    yield
    for name, value in saved.items():
        setattr(T, name, value)
    conn = get_connection()
    try:
        schema.drop_scratch_schema(conn)
    finally:
        conn.close()


@pytest.fixture(autouse=True)
def clean_db(scratch_db):
    """Every test starts with empty scratch tables, and can never see real data."""
    from backend.storage.oracle import tables as T
    from backend.storage.oracle.connection import get_connection

    assert T.USERS == "pt_app_users" and T.DOCUMENTS == "pt_documents", "the tests must use the scratch tables"
    conn = get_connection()
    try:
        schema.clear_scratch_rows(conn)
    finally:
        conn.close()
    from backend.features.system import storage_usage
    storage_usage._logged_on = None
    yield


# ------------------------------------------------------------------ settings, models, folders

@pytest.fixture(autouse=True)
def pinned_settings(monkeypatch, tmp_path, request):
    """The same settings in every test, whatever is in backend/.env."""
    from backend.core.config import settings

    values = dict(
        chat_model="test-model", think_level="low", qwen_think=False, answer_language="english", followup_suggestions=3,
        search_mode="hybrid", search_top_k=20, min_similarity=0.40, relative_gap=0.06, max_chunks=5,
        keyword_min_score=30.0, keyword_keep_top=2, rrf_k=60,
        chunk_size=1200, chunk_overlap=200, embed_batch_size=16,
        speech_enabled=True, stt_language="auto", stt_hindi_as_urdu=True, max_audio_seconds=60, max_audio_mb=10,
        tts_max_chars=3000,
        user_upload_days=5, max_upload_mb=5, max_grant_days=90,
        chat_keep_months=2, audit_keep_months=2, archive_dir=str(tmp_path / "archives"),
        db_storage_limit_gb=12.0, db_storage_warn_percent=70.0,
        cookie_secure=False, trust_proxy_headers=False,
        upload_staging_dir=str(tmp_path / "staging"), user_uploads_dir=str(tmp_path / "user_uploads"),
        knowledge_base_dir=str(tmp_path / "kb"),
    )
    if "real_models" in request.keywords:               # a real-model test uses the models named in backend/.env
        for name in ("chat_model", "think_level", "qwen_think"):
            values.pop(name)
    for name, value in values.items():
        assert hasattr(settings, name), f"unknown setting {name}"
        monkeypatch.setattr(settings, name, value)
    return settings


@pytest.fixture(autouse=True)
def fake_embed(monkeypatch, request):
    """The embedding model is replaced (unless the test is marked real_models)."""
    fake = FakeEmbedder()
    if "real_models" not in request.keywords:
        from backend.core import llm
        monkeypatch.setattr(llm.ollama_client, "embed", fake.embed)
    return fake


@pytest.fixture(autouse=True)
def fake_llm(monkeypatch, request):
    """The chat model is replaced (unless the test is marked real_models). Queue replies with fake_llm.say(...)."""
    fake = FakeLLM()
    if "real_models" not in request.keywords:
        from backend.core import llm
        monkeypatch.setattr(llm.ollama_client, "chat", fake.chat)
        monkeypatch.setattr(llm, "_cannot_think", set())
    return fake


# ------------------------------------------------------------------ people and HTTP clients

@pytest.fixture
def app():
    import backend.main as main
    return main.app


@pytest.fixture
def anon(app):
    """A browser that is not logged in."""
    return TestClient(app)


@pytest.fixture
def make_user():
    """make_user("e1001", role="USER", password=..., must_change=False, department="Ops") -> namespace."""
    from backend.features.auth import passwords
    from backend.features.departments import service as departments
    from backend.features.users import service as users

    def make(employee_no="e1001", role="USER", password="UserPass12345", must_change=False, department="Ops",
             first="Sara", last="Khan", designation="Operator", expires=None):
        dept = departments.find_department_by_name(department) or departments.create_department(department)
        user = users.create_user(employee_no, first, last, dept["department_id"], designation,
                                 passwords.hash_password(password), role, must_change, expires)
        return SimpleNamespace(user=user, employee_no=user.employee_no, password=password, department=dept)
    return make


@pytest.fixture
def login(app):
    """login(person) -> a TestClient that is logged in as that person."""
    def do(person, password=None):
        client = TestClient(app)
        response = client.post("/api/auth/login", json={"username": person.employee_no, "password": password or person.password})
        assert response.status_code == 200, response.text
        return client
    return do


@pytest.fixture
def admin(make_user):
    return make_user("admin1", role="ADMIN", password="AdminPass12345", first="Amina", last="Rahman", department="Management")


@pytest.fixture
def admin_client(admin, login):
    return login(admin)


@pytest.fixture
def user_client(make_user, login):
    return login(make_user("e1001"))


# ------------------------------------------------------------------ documents

@pytest.fixture
def index_text(tmp_path):
    """index_text("a.txt", "some text", owner=None) -> IngestResult. Indexes a small text file into the scratch
    tables (with the fake embedder), as the upload does. owner="e1001" makes it a USER_UPLOAD of that user."""
    from backend.features.documents.ingestion import pipeline

    def do(name, text, owner=None, expires_at=None, force=False):
        folder = tmp_path / "files"
        folder.mkdir(exist_ok=True)
        path = folder / name
        path.write_text(text, encoding="utf-8")
        return pipeline.ingest_file(path, "USER_UPLOAD" if owner else "KNOWLEDGE", owner, expires_at, force)
    return do


@pytest.fixture
def inline_worker(monkeypatch):
    """Index uploaded files at once (in the test's own thread) instead of in the background worker thread."""
    from backend.features.documents.ingestion import pipeline, worker
    from backend.features.documents import my_router, router

    def run_now(path, force=False, source_type="KNOWLEDGE", owner_user=None, expires_at=None):
        try:
            pipeline.ingest_file(path, source_type=source_type, owner_user=owner_user, expires_at=expires_at, force=force)
        finally:
            worker._remove_staged_copy(path)
    monkeypatch.setattr(router, "enqueue", run_now)
    monkeypatch.setattr(my_router, "enqueue", run_now)
    return run_now


def documents_by_name() -> dict:
    """All scratch documents: {file_name: row}. (For assertions; reads the scratch table.)"""
    from backend.storage.oracle.connection import get_connection

    conn = get_connection()
    try:
        cur = conn.cursor()
        cur.execute("SELECT file_name, status, source_type, owner_user, error_message, chunk_count, page_count, doc_id "
                    "FROM pt_documents")
        return {r[0]: dict(zip(("file_name", "status", "source_type", "owner_user", "error_message", "chunk_count",
                                "page_count", "doc_id"), r)) for r in cur.fetchall()}
    finally:
        conn.close()


def count_rows(table: str) -> int:
    assert table.startswith("pt_")
    from backend.storage.oracle.connection import get_connection

    conn = get_connection()
    try:
        cur = conn.cursor()
        cur.execute(f"SELECT COUNT(*) FROM {table}")
        return cur.fetchone()[0]
    finally:
        conn.close()


@pytest.fixture
def db():
    """Small helpers to look into the scratch tables."""
    return SimpleNamespace(documents=documents_by_name, count=count_rows, execute=run_sql)


def run_sql(sql: str, binds: dict | None = None) -> None:
    """Change scratch rows directly (for example to make a chat old). Only pt_ tables."""
    assert "pt_" in sql
    from backend.storage.oracle.connection import get_connection

    conn = get_connection()
    try:
        conn.cursor().execute(sql, binds or {})
        conn.commit()
    finally:
        conn.close()


@pytest.fixture
def audit_events():
    """audit_events(action=None) -> the audit rows (newest first), optionally of one action."""
    from backend.features.audit import service as audit_log

    def get(action=None, **filters):
        rows, _ = audit_log.query(1, 500, user=None, department_id=None, action=action, date_from=None,
                                  date_to=None, success=None, **filters)
        return rows
    return get


# ------------------------------------------------------------------ PostgreSQL (a throwaway server; skipped when none is configured)

@pytest.fixture(scope="session")
def pg_server():
    """The throwaway PostgreSQL test server: PG_TEST_PORT must be set (see tests/pg_test_server.py). Creates the database
    `test_safety_ai` from the real scripts in backend/sql/postgres and points the PG_* settings at it. Never the real
    database: the port must differ from PG_PORT and the host is always 127.0.0.1."""
    import pg_support
    from backend.core.config import settings

    port = pg_support.test_port()
    if port is None:
        pytest.skip("no PostgreSQL test server: start one with tests/pg_test_server.py and set PG_TEST_PORT")
    if port == settings.pg_port:
        pytest.fail(f"PG_TEST_PORT {port} is the port of the real PostgreSQL (PG_PORT): refusing to run the tests there.")
    try:
        pg_support.create_test_database(port)
    except Exception as exc:
        pytest.skip(f"the PostgreSQL test server on port {port} is not usable: {type(exc).__name__}: {str(exc)[:200]}")
    from backend.storage.postgres import connection

    saved = {k: getattr(settings, k) for k in ("pg_host", "pg_port", "pg_database", "pg_user", "pg_password", "pg_pool_min", "pg_pool_max")}
    settings.pg_host, settings.pg_port, settings.pg_database = pg_support.HOST, port, pg_support.DATABASE
    settings.pg_user, settings.pg_password, settings.pg_pool_min, settings.pg_pool_max = "safety_app", "", 1, 4
    connection.close_pool()
    yield port
    connection.close_pool()
    for key, value in saved.items():
        setattr(settings, key, value)
    pg_support.drop_test_database(port)


@pytest.fixture
def pg(pg_server):
    """The PostgreSQL stores on an EMPTY test database. `pg.sql(...)` runs a statement and returns its rows."""
    import pg_support
    from backend.storage.postgres.chunks import PostgresChunkSearch
    from backend.storage.postgres.documents import PostgresDocumentStore
    from backend.storage.postgres.health import PostgresHealth

    def sql(statement, params=None):
        with pg_support.connect(pg_server, pg_support.DATABASE, "safety_app") as conn:
            cur = conn.execute(statement, params)
            return cur.fetchall() if cur.description else None

    sql("DROP FUNCTION IF EXISTS pt_refuse_last() CASCADE")           # left behind by a failed test that planted a trigger
    sql("TRUNCATE " + ", ".join(pg_support.TABLES) + " RESTART IDENTITY CASCADE")
    return SimpleNamespace(documents=PostgresDocumentStore(), chunks=PostgresChunkSearch(), health=PostgresHealth(), sql=sql)
