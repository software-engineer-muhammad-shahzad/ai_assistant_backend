"""Shared fixtures of the test suite. Run everything with:   python -m pytest backend/tests -q

How the tests are kept safe and fast
  * Every test runs on PostgreSQL: the THROWAWAY test server (pg_test_server.py, 127.0.0.1, port 55432 or PG_TEST_PORT),
    database test_safety_ai, built once per run from the real scripts in backend/sql/postgres. If the server is not
    running it is started for the run and stopped again at the end. Every test starts with empty tables.
  * The real databases are never used: db_guard.py refuses every PostgreSQL connection that is not the test server with a
    test_ database.
  * The chat model, the embedding model and the speech models are replaced by fakes (tests/fakes.py).
    A test that really needs them is marked  @pytest.mark.real_models  and runs only with  --real-models.
  * Settings are pinned in an autouse fixture, so the user's .env does not change any result.
"""
from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[2]          # D:\ai_assitant
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import db_guard  # noqa: E402  (tests/db_guard.py)

db_guard.install()                                  # must come before anything imports the application

import pytest  # noqa: E402
from fastapi.testclient import TestClient  # noqa: E402

import pg_support  # noqa: E402  (tests/pg_support.py)
from fakes import FakeEmbedder, FakeLLM  # noqa: E402


TEST_SERVER_PORT = 55432


def pytest_addoption(parser):
    parser.addoption("--real-models", action="store_true", default=False,
                     help="also run the tests that need the real Ollama models (slow)")


def pytest_collection_modifyitems(config, items):
    if not (config.getoption("--real-models") or os.environ.get("RUN_REAL_MODELS") == "1"):
        skip = pytest.mark.skip(reason="needs the real models: run with --real-models")
        for item in items:
            if "real_models" in item.keywords:
                item.add_marker(skip)


# ------------------------------------------------------------------ the PostgreSQL test server and database

_server = {"started_here": False, "saved": None}


def _server_command(action: str, port: int) -> subprocess.CompletedProcess:
    return subprocess.run([sys.executable, str(Path(__file__).resolve().parent / "pg_test_server.py"), action],
                          capture_output=True, text=True, env={**os.environ, "PG_TEST_PORT": str(port)}, timeout=180)


def pytest_sessionstart(session):
    """Start the throwaway server if needed, create the database test_safety_ai and point the PG_* settings at it."""
    if session.config.option.collectonly:
        return
    from backend.core.config import settings
    from backend.storage.postgres import connection

    try:
        given = pg_support.test_port()
        port = given or TEST_SERVER_PORT
        if port in db_guard.real_ports():
            pytest.exit(f"PG_TEST_PORT {port} is the port of the real PostgreSQL: refusing to run the tests there.", 2)
        os.environ["PG_TEST_PORT"] = str(port)                  # db_guard allows exactly this port
        if given is None and "running" not in _server_command("status", port).stdout:
            started = _server_command("start", port)
            if started.returncode:
                pytest.exit(f"The PostgreSQL test server could not be started on port {port}: "
                            f"{''.join((started.stdout + started.stderr).strip().splitlines()[-1:])[:300]}  (tests/pg_test_server.py; PG_BIN)", 2)
            _server["started_here"] = True
        pg_support.create_test_database(port)
    except pytest.exit.Exception:
        raise
    except Exception as exc:
        _stop_server()
        pytest.exit(f"The PostgreSQL test server on port {os.environ.get('PG_TEST_PORT')} cannot be used: "
                    f"{type(exc).__name__}: {str(exc)[:300]}", 2)
    keys = ("pg_host", "pg_port", "pg_database", "pg_user", "pg_password", "pg_pool_min", "pg_pool_max")
    _server["saved"] = {k: getattr(settings, k) for k in keys}
    settings.pg_host, settings.pg_port, settings.pg_database = pg_support.HOST, port, pg_support.DATABASE
    settings.pg_user, settings.pg_password, settings.pg_pool_min, settings.pg_pool_max = "safety_app", "", 1, 4
    connection.close_pool()


def _stop_server() -> None:
    if _server["started_here"]:
        _server_command("stop", int(os.environ["PG_TEST_PORT"]))
        _server["started_here"] = False


def pytest_unconfigure(config):
    if _server["saved"] is None:
        _stop_server()
        return
    from backend.core.config import settings
    from backend.storage.postgres import connection
    try:
        connection.close_pool()
        pg_support.drop_test_database(int(os.environ["PG_TEST_PORT"]))
    finally:
        for key, value in _server["saved"].items():
            setattr(settings, key, value)
        _server["saved"] = None
        _stop_server()


@pytest.fixture(scope="session")
def pg_admin(pg_server):
    """One connection to the test database, used to empty the tables before every test."""
    with pg_support.connect(pg_server, pg_support.DATABASE, "safety_app") as conn:
        conn.execute("SET lock_timeout = '20s'")
        yield conn


@pytest.fixture(autouse=True)
def clean_db(pinned_settings, pg_admin):
    """Every test starts with empty tables in the test database, and can never see real data."""
    assert pinned_settings.pg_database == pg_support.DATABASE and pinned_settings.pg_database.startswith("test_")
    pg_admin.execute("DROP FUNCTION IF EXISTS refuse_for_test() CASCADE")   # left behind by a failed test with a trigger
    pg_admin.execute("TRUNCATE " + ", ".join(pg_support.TABLES) + " RESTART IDENTITY CASCADE")
    from backend.features.system import storage_usage
    storage_usage._logged_on = None
    yield


# ------------------------------------------------------------------ settings, models, folders

@pytest.fixture(autouse=True)
def pinned_settings(monkeypatch, tmp_path, request):
    """The same settings in every test, whatever is in backend/.env."""
    from backend.core.config import settings

    values = dict(
        pg_data_dir="", pg_keyword_min_rank=0.09, pg_disk_warn_free_percent=15.0,
        chat_model="test-model", chat_think=False, chat_num_ctx=4096, ollama_keep_alive="24h", answer_language="same_as_question", followup_suggestions=0, suggestion_temperature=0.7, answer_temperature=0.0, answer_seed=42, more_suggestions_max_rounds=2, examples_enabled=False, example_min_score=0.6, examples_pages_per_question=20, examples_min_per_doc=3, examples_max_per_doc=15,
        search_mode="hybrid", second_chance_enabled=True, trigram_enabled=True, search_top_k=20, min_similarity=0.40, relative_gap=0.06, max_chunks=5,
        keyword_keep_top=2, rrf_k=60, rerank_enabled=False, rerank_model_path="", rerank_candidates=30, rerank_top_k=5, rerank_min_score=0.30, rerank_max_per_doc=0,
        chunk_size=1200, chunk_overlap=200, embed_batch_size=16,
        speech_enabled=True, stt_language="auto", stt_hindi_as_urdu=True, max_audio_seconds=60, max_audio_mb=10,
        tts_max_chars=3000,
        user_upload_days=5, max_upload_mb=5, max_grant_days=90,
        chat_keep_months=2, feedback_keep_months=12, feedback_candidates_file=str(tmp_path / "sets" / "feedback_candidates.jsonl"), audit_keep_months=2, archive_dir=str(tmp_path / "archives"), display_timezone="Asia/Karachi",
        cookie_secure=False, trust_proxy_headers=False,
        upload_staging_dir=str(tmp_path / "staging"), user_uploads_dir=str(tmp_path / "user_uploads"),
        knowledge_base_dir=str(tmp_path / "kb"),
        backup_dir=str(tmp_path / "backups"), backup_keep=14,          # never the real backup folder
        pg_admin_user="postgres",
    )
    if "real_models" in request.keywords:               # a real-model test uses the models named in backend/.env
        for name in ("chat_model", "chat_think", "chat_num_ctx", "ollama_keep_alive"):
            values.pop(name)
    for name, value in values.items():
        assert hasattr(settings, name), f"unknown setting {name}"
        monkeypatch.setattr(settings, name, value)
    import backend.storage
    monkeypatch.setattr(backend.storage, "_storage", None)      # every test builds its own storage()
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
def no_condense_by_default(monkeypatch):
    """The follow-up rewrite is one more chat-model call. The other tests queue exact replies for the answer, so it is off
    there; tests/test_condense.py turns it on and replaces the model."""
    from backend.core.config import settings
    monkeypatch.setattr(settings, "condense_enabled", False)


@pytest.fixture(autouse=True)
def fake_llm(monkeypatch, request):
    """The chat model is replaced (unless the test is marked real_models). Queue replies with fake_llm.say(...)."""
    fake = FakeLLM()
    if "real_models" not in request.keywords:
        from backend.core import llm
        monkeypatch.setattr(llm.ollama_client, "chat", fake.chat)
        monkeypatch.setattr(llm, "_client", lambda timeout=None: llm.ollama_client)      # short-timeout calls are faked too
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
    """index_text("a.txt", "some text", owner=None) -> IngestResult. Indexes a small text file into the test
    database (with the fake embedder), as the upload does. owner="e1001" makes it a USER_UPLOAD of that user."""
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


DOCUMENT_FIELDS = ("file_name", "status", "source_type", "owner_user", "error_message", "chunk_count", "page_count",
                   "doc_id")


def _test_database():
    """A connection to the test database (never anything else)."""
    from backend.core.config import settings
    assert settings.pg_database.startswith("test_")
    return pg_support.connect(settings.pg_port, pg_support.DATABASE, "safety_app")


def documents_by_name() -> dict:
    """All documents of the test database: {file_name: row}. (For assertions.)"""
    with _test_database() as conn:
        rows = conn.execute(f"SELECT {', '.join(DOCUMENT_FIELDS)} FROM documents").fetchall()
    return {r[0]: dict(zip(DOCUMENT_FIELDS, r)) for r in rows}


def count_rows(table: str) -> int:
    assert table in pg_support.TABLES, table
    with _test_database() as conn:
        return conn.execute(f"SELECT COUNT(*) FROM {table}").fetchone()[0]


def run_sql(sql: str, params: dict | None = None) -> None:
    """Change rows of the test database directly (for example to make a chat old). Parameters: %(name)s."""
    with _test_database() as conn:
        conn.execute(sql, params)


@pytest.fixture
def db():
    """Small helpers to look into the tables of the test: documents(), count(table), execute(sql, params)."""
    return SimpleNamespace(documents=documents_by_name, count=count_rows, execute=run_sql)


@pytest.fixture
def audit_events():
    """audit_events(action=None) -> the audit rows (newest first), optionally of one action."""
    from backend.features.audit import service as audit_log

    def get(action=None, **filters):
        rows, _ = audit_log.query(1, 500, user=None, department_id=None, action=action, date_from=None,
                                  date_to=None, success=None, **filters)
        return rows
    return get


# ------------------------------------------------------------------ the PostgreSQL stores

@pytest.fixture(scope="session")
def pg_server():
    """The port of the throwaway test server (started in pytest_sessionstart, with the database test_safety_ai)."""
    return int(os.environ["PG_TEST_PORT"])


@pytest.fixture
def pg(pg_server):
    """The PostgreSQL stores on the (empty) test database. `pg.sql(...)` runs a statement and returns its rows."""
    from backend.storage.postgres.chunks import PostgresChunkSearch
    from backend.storage.postgres.documents import PostgresDocumentStore
    from backend.storage.postgres.health import PostgresHealth

    def sql(statement, params=None):
        with pg_support.connect(pg_server, pg_support.DATABASE, "safety_app") as conn:
            cur = conn.execute(statement, params)
            return cur.fetchall() if cur.description else None

    return SimpleNamespace(documents=PostgresDocumentStore(), chunks=PostgresChunkSearch(), health=PostgresHealth(), sql=sql)
