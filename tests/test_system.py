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
    from backend.core import llm
    monkeypatch.setattr(llm, "missing_models", lambda: [])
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


# ------------------------------------------------------------------ settings are checked at start-up

def config_output(**env):
    code = ("from backend.core.config import settings as s; "
            "print(s.chat_num_ctx, s.ollama_keep_alive, s.followup_suggestions, s.answer_language, s.search_mode, s.ollama_timeout_seconds)")
    result = subprocess.run([sys.executable, "-c", code], cwd=ROOT, capture_output=True, text=True, env={**os.environ, **env})
    return result.returncode, result.stdout + result.stderr


def test_invalid_settings_fall_back_with_a_message():
    code, out = config_output(CHAT_NUM_CTX="512", FOLLOWUP_SUGGESTIONS="9", ANSWER_LANGUAGE="klingon",
                              SEARCH_MODE="magic", OLLAMA_TIMEOUT_SECONDS="-5")
    assert code == 0
    for text in ("CHAT_NUM_CTX must be at least 1024", "FOLLOWUP_SUGGESTIONS 9 is not valid",
                 "ANSWER_LANGUAGE 'klingon' is not valid", "SEARCH_MODE 'magic' is not valid",
                 "OLLAMA_TIMEOUT_SECONDS must be above 0"):
        assert text in out, text
    assert out.strip().splitlines()[-1] == "4096 24h 3 same_as_question hybrid 900.0"


def test_old_think_settings_are_reported_not_used():
    code, out = config_output(THINK_LEVEL="high", QWEN_THINK="true")
    assert code == 0 and "THINK_LEVEL is no longer used; remove it" in out and "QWEN_THINK is no longer used; rename it to CHAT_THINK" in out


def test_valid_settings_are_read_from_the_environment():
    code, out = config_output(CHAT_NUM_CTX="8192", OLLAMA_KEEP_ALIVE="-1", FOLLOWUP_SUGGESTIONS="0", ANSWER_LANGUAGE="SAME_AS_QUESTION",
                              SEARCH_MODE="vector", OLLAMA_TIMEOUT_SECONDS="900")
    assert code == 0 and out.strip().splitlines()[-1] == "8192 -1 0 same_as_question vector 900.0"


@pytest.mark.parametrize("env,message", [
    ({"PG_PASSWORD": ""}, "PG_PASSWORD is required"),
    ({"JWT_SECRET": "too-short"}, "JWT_SECRET"),
    ({"CORS_ORIGINS": "*"}, "CORS_ORIGINS"),
])
def test_unsafe_or_unsupported_settings_stop_the_server(env, message):
    code, out = config_output(**env)
    assert code != 0 and message in out and "RuntimeError" in out


def pg_output(**env):
    code = ("from backend.core.config import settings as s; "
            "print(s.pg_host, s.pg_port, s.pg_database, s.pg_user, s.pg_pool_min, s.pg_pool_max, hasattr(s, 'db_backend'))")
    result = subprocess.run([sys.executable, "-c", code], cwd=ROOT, capture_output=True, text=True, env={**os.environ, **env})
    return result.returncode, result.stdout + result.stderr


def test_postgres_settings_have_defaults_and_the_password_is_never_printed():
    code, out = pg_output(PG_PASSWORD="s3cret-value-123")
    assert code == 0 and out.strip().splitlines()[-1] == "localhost 5432 safety_ai safety_app 1 10 False"
    assert "s3cret-value-123" not in out


def test_old_settings_left_in_an_env_file_are_ignored():
    code, out = pg_output(DB_BACKEND="oracle", ORACLE_USER="someone", ORACLE_PASSWORD="", ORACLE_DSN="nowhere:1/none",
                          KEYWORD_MIN_SCORE="not a number", DB_STORAGE_LIMIT_GB="-1", DB_STORAGE_WARN_PERCENT="900")
    assert code == 0 and out.strip().splitlines()[-1].endswith(" False"), out
    assert not [l for l in out.splitlines() if l.startswith("[config]") and "no longer used" not in l]   # not even a warning


def test_invalid_postgres_pool_settings_fall_back_with_a_message():
    code, out = pg_output(PG_PORT="99999", PG_POOL_MIN="0", PG_POOL_MAX="0")
    assert code == 0 and "PG_PORT must be between" in out and "PG_POOL_MIN must be at least 1" in out
    assert out.strip().splitlines()[-1] == "localhost 5432 safety_ai safety_app 1 10 False"
