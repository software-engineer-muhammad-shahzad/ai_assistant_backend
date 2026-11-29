"""System: health routes, the database storage monitor and its daily warning, and the settings checks."""
from __future__ import annotations

import os
import subprocess
import sys
from datetime import timedelta

import pytest

from backend.core.config import settings
from backend.core.timeutil import utcnow
from backend.features.system import maintenance, storage_usage
from backend.storage.errors import StorageFull

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
GB = 1024 ** 3


# ------------------------------------------------------------------ health

def test_health_is_open_and_the_rest_is_for_administrators(anon, user_client, admin_client):
    assert anon.get("/api/health").json() == {"status": "ok"}
    assert user_client.get("/api/health/db").status_code == 403
    assert user_client.get("/api/health/ollama").status_code == 403


def test_health_db_counts_the_stored_documents_and_chunks(admin_client, index_text, db):
    assert admin_client.get("/api/health/db").json() == {"backend": "postgres", "database": "connected", "documents": 0, "chunks": 0}
    index_text("a.txt", "First document text about safety. " * 5)
    index_text("b.txt", "Second document text about ladders. " * 5)
    body = admin_client.get("/api/health/db").json()
    assert body["documents"] == 2 and body["chunks"] == db.count("document_chunks") >= 2


def test_health_ollama_checks_the_embedding_size(admin_client, fake_embed, monkeypatch):
    body = admin_client.get("/api/health/ollama").json()
    assert body["ollama"] == "connected" and body["embedding_size"] == 1024 and body["embed_model"] == settings.embed_model
    from backend.core import llm
    monkeypatch.setattr(llm.ollama_client, "embed", lambda **k: (_ for _ in ()).throw(ConnectionError("refused")))
    r = admin_client.get("/api/health/ollama")
    assert r.status_code == 503 and "Ollama error" in r.json()["detail"]


# ------------------------------------------------------------------ database storage monitor

def fixed_disk(monkeypatch, folder, free, total=100 * 1024 ** 3):
    """The disk of the PostgreSQL data folder as the tests want it (the report measures it with shutil.disk_usage)."""
    from backend.storage.postgres import monitor
    monkeypatch.setattr(settings, "pg_data_dir", str(folder))
    monkeypatch.setattr(monitor.shutil, "disk_usage", lambda path: (total, total - free, free))

@pytest.mark.oracle26ai
def test_the_storage_report_adds_up(admin_client, index_text):
    index_text("a.txt", "Some text for the storage report. " * 20)
    r = admin_client.get("/api/admin/storage")
    assert r.status_code == 200
    j = r.json()
    assert j["limit_gb"] == 12 and j["warn_percent"] == 70 and j["warning"] is False and j["used_bytes"] > 0
    assert j["used_mb"] == pytest.approx(j["used_bytes"] / 1048576, abs=0.01)
    assert j["percent_used"] == pytest.approx(j["used_bytes"] / (12 * GB) * 100, abs=0.01)
    assert j["remaining_mb"] == pytest.approx((12 * GB - j["used_bytes"]) / 1048576, abs=0.1)
    assert [b["key"] for b in j["breakdown"]] == ["DOCUMENTS", "DOCUMENT_CHUNKS", "TEXT_INDEX", "AUDIT_LOG", "CHAT_HISTORY", "OTHER"]
    assert sum(b["bytes"] for b in j["breakdown"]) == j["used_bytes"]                    # the parts add up to the total
    assert all(b["label"] for b in j["breakdown"]) and sum(b["percent_of_used"] for b in j["breakdown"]) == pytest.approx(100, abs=0.5)
    assert next(b for b in j["breakdown"] if b["key"] == "DOCUMENT_CHUNKS")["bytes"] > 0


def test_the_estimate_of_how_much_more_fits(admin_client, index_text, db, monkeypatch, tmp_path):
    fixed_disk(monkeypatch, tmp_path, free=50 * GB)
    index_text("a.txt", "Some text for the storage report. " * 20)
    j = admin_client.get("/api/admin/storage").json()
    chunks = j["chunks"]
    assert chunks["count"] == db.count("document_chunks") and chunks["pages_indexed"] == 1
    by_key = {b["key"]: b["bytes"] for b in j["breakdown"]}
    assert chunks["avg_bytes_per_chunk"] == round((by_key["DOCUMENT_CHUNKS"] + by_key["TEXT_INDEX"]) / chunks["count"])
    assert j["estimate"]["more_chunks"] == int(50 * GB / ((by_key["DOCUMENT_CHUNKS"] + by_key["TEXT_INDEX"]) / chunks["count"]))
    assert j["estimate"]["more_pages"] == int(j["estimate"]["more_chunks"] / chunks["chunks_per_page"])


def test_with_no_chunks_there_is_no_estimate(admin_client):
    j = admin_client.get("/api/admin/storage").json()
    assert j["chunks"]["count"] == 0 and j["chunks"]["avg_bytes_per_chunk"] is None and j["estimate"] == {"more_chunks": None, "more_pages": None}


@pytest.mark.oracle26ai
def test_the_limit_setting_changes_the_percentage(admin_client, monkeypatch):
    monkeypatch.setattr(settings, "db_storage_limit_gb", 1)
    j = admin_client.get("/api/admin/storage").json()
    assert j["limit_gb"] == 1 and j["percent_used"] == pytest.approx(j["used_bytes"] / GB * 100, abs=0.01)


def test_only_administrators_see_the_storage(user_client, anon):
    assert user_client.get("/api/admin/storage").status_code == 403 and anon.get("/api/admin/storage").status_code == 401


def test_above_the_warning_level_one_audit_event_is_written_per_day(admin_client, monkeypatch, tmp_path, audit_events):
    fixed_disk(monkeypatch, tmp_path, free=50 * GB)                                     # 50 of 100 GB free
    assert admin_client.get("/api/admin/storage").json()["warning"] is False and audit_events("STORAGE_WARNING") == []
    monkeypatch.setattr(settings, "pg_disk_warn_free_percent", 99.9)                    # less than that is free
    assert admin_client.get("/api/admin/storage").json()["warning"] is True
    first = audit_events("STORAGE_WARNING")
    assert len(first) == 1 and first[0]["username"] == "system" and first[0]["target_type"] == "STORAGE"
    assert first[0]["details"]["warn_free_percent"] == 99.9 and first[0]["details"]["disk_free_percent"] == 50.0
    admin_client.get("/api/admin/storage")
    assert len(audit_events("STORAGE_WARNING")) == 1                                    # opening the page again: still one
    assert maintenance.check_storage() == 0                                             # the daily job: already logged today
    storage_usage._logged_on = None                                                     # a restart: the audit log remembers
    assert storage_usage.check_and_warn() is False and len(audit_events("STORAGE_WARNING")) == 1
    real = storage_usage.utcnow
    monkeypatch.setattr(storage_usage, "utcnow", lambda: real() + timedelta(days=1, minutes=5))
    assert storage_usage.check_and_warn() is True                                       # the next day: a new event
    assert len(audit_events("STORAGE_WARNING")) == 2


def test_the_daily_job_writes_the_warning_when_needed(monkeypatch, tmp_path, audit_events):
    fixed_disk(monkeypatch, tmp_path, free=50 * GB)
    monkeypatch.setattr(settings, "pg_disk_warn_free_percent", 99.9)
    assert maintenance.check_storage() == 1 and maintenance.check_storage() == 0
    assert len(audit_events("STORAGE_WARNING")) == 1


def test_a_failing_warning_never_breaks_the_report(admin_client, monkeypatch):
    monkeypatch.setattr(storage_usage, "check_and_warn", lambda data=None: (_ for _ in ()).throw(RuntimeError("audit down")))
    assert admin_client.get("/api/admin/storage").status_code == 200


@pytest.mark.oracle26ai
def test_the_storage_full_message_names_the_limit():
    assert str(StorageFull(12)) == "Database storage limit reached (Oracle Free 12 GB). Contact the administrator."
    assert "Oracle Free 20 GB" in str(StorageFull(20))


# ------------------------------------------------------------------ settings are checked at start-up

def config_output(**env):
    code = ("from backend.core.config import settings as s; "
            "print(s.think_level, s.followup_suggestions, s.db_storage_limit_gb, s.db_storage_warn_percent, "
            "s.answer_language, s.search_mode, s.ollama_timeout_seconds, s.db_backend)")
    result = subprocess.run([sys.executable, "-c", code], cwd=ROOT, capture_output=True, text=True, env={**os.environ, **env})
    return result.returncode, result.stdout + result.stderr


def test_invalid_settings_fall_back_with_a_message():
    code, out = config_output(THINK_LEVEL="extreme", FOLLOWUP_SUGGESTIONS="9", DB_STORAGE_LIMIT_GB="0",
                              DB_STORAGE_WARN_PERCENT="150", ANSWER_LANGUAGE="klingon", SEARCH_MODE="magic",
                              OLLAMA_TIMEOUT_SECONDS="-5")
    assert code == 0
    for text in ("THINK_LEVEL 'extreme' is not valid", "FOLLOWUP_SUGGESTIONS 9 is not valid", "DB_STORAGE_LIMIT_GB must be above 0",
                 "DB_STORAGE_WARN_PERCENT must be above 0", "ANSWER_LANGUAGE 'klingon' is not valid",
                 "SEARCH_MODE 'magic' is not valid", "OLLAMA_TIMEOUT_SECONDS must be above 0"):
        assert text in out, text
    assert out.strip().splitlines()[-1] == "low 3 12.0 70.0 english hybrid 900.0 postgres"


def test_valid_settings_are_read_from_the_environment():
    code, out = config_output(THINK_LEVEL="HIGH", FOLLOWUP_SUGGESTIONS="0", DB_STORAGE_LIMIT_GB="20",
                              DB_STORAGE_WARN_PERCENT="80", ANSWER_LANGUAGE="SAME_AS_QUESTION", SEARCH_MODE="vector",
                              OLLAMA_TIMEOUT_SECONDS="900")
    assert code == 0 and out.strip().splitlines()[-1] == "high 0 20.0 80.0 same_as_question vector 900.0 postgres"


@pytest.mark.parametrize("env,message", [
    ({"DB_BACKEND": "mysql"}, "DB_BACKEND 'mysql' is not supported"),
    ({"DB_BACKEND": "postgres", "PG_PASSWORD": ""}, "PG_PASSWORD is required when DB_BACKEND=postgres"),
    ({"JWT_SECRET": "too-short"}, "JWT_SECRET"),
    ({"CORS_ORIGINS": "*"}, "CORS_ORIGINS"),
])
def test_unsafe_or_unsupported_settings_stop_the_server(env, message):
    code, out = config_output(**env)
    assert code != 0 and message in out and "RuntimeError" in out


def pg_output(**env):
    code = ("from backend.core.config import settings as s; "
            "print(s.db_backend, s.pg_host, s.pg_port, s.pg_database, s.pg_user, s.pg_pool_min, s.pg_pool_max)")
    result = subprocess.run([sys.executable, "-c", code], cwd=ROOT, capture_output=True, text=True, env={**os.environ, **env})
    return result.returncode, result.stdout + result.stderr


def test_postgres_settings_have_defaults_and_the_password_is_never_printed():
    code, out = pg_output(DB_BACKEND="postgres", PG_PASSWORD="s3cret-value-123")
    assert code == 0 and out.strip().splitlines()[-1] == "postgres localhost 5432 safety_ai safety_app 1 10"
    assert "s3cret-value-123" not in out


def test_the_password_is_only_required_when_postgres_is_selected():
    code, out = pg_output(DB_BACKEND="oracle", PG_PASSWORD="")
    assert code == 0 and out.strip().splitlines()[-1].startswith("oracle ")
    code, out = pg_output(DB_BACKEND="postgres", PG_PASSWORD="")
    assert code != 0 and "PG_PASSWORD is required" in out


def test_invalid_postgres_pool_settings_fall_back_with_a_message():
    code, out = pg_output(PG_PORT="99999", PG_POOL_MIN="0", PG_POOL_MAX="0")
    assert code == 0 and "PG_PORT must be between" in out and "PG_POOL_MIN must be at least 1" in out
    assert out.strip().splitlines()[-1] == "postgres localhost 5432 safety_ai safety_app 1 10"
