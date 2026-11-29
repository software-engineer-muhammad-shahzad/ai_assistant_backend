"""The department profile: loading and checking profile.toml, .env overrides, and GET /api/profile."""
from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

import pytest

from backend.core.config import settings
from backend.core.profile import OVERRIDES, ProfileError, effective_settings, load_profile

BACKEND = Path(__file__).resolve().parents[1]
ROOT = BACKEND.parent
SAFETY = (BACKEND / "profiles" / "safety" / "profile.toml").read_text(encoding="utf-8")


def write(tmp_path: Path, text: str, profile_id: str = "safety") -> Path:
    folder = tmp_path / "profiles" / profile_id
    folder.mkdir(parents=True)
    (folder / "profile.toml").write_text(text, encoding="utf-8")
    return tmp_path / "profiles"


def changed(old: str, new: str) -> str:
    assert SAFETY.count(old) == 1, old
    return SAFETY.replace(old, new)


# ------------------------------------------------------------------ the Safety profile

def test_the_safety_profile_holds_todays_names_texts_and_settings():
    profile = load_profile("safety", BACKEND / "profiles")
    assert (profile.id, profile.name) == ("safety", "Safety Assistant")
    assert profile.texts["source_knowledge"] == "Policies / SOPs / Regulations / Directives"
    assert profile.texts["source_records"] == "Database records"
    assert profile.texts["not_found_knowledge"] == "The policies, SOPs, regulations and directives do not mention this."
    assert profile.texts["not_found_all"] == "I could not find this in the approved documents."
    assert dict(profile.settings) == {
        "chat_keep_months": 2, "audit_keep_months": 2, "user_upload_days": 5, "chat_attachment_days": 5,
        "answer_language": "english", "followup_suggestions": 3, "max_upload_mb": 50,
        "allowed_upload_types": ("pdf", "docx", "pptx", "xlsx", "csv", "txt", "jpg", "jpeg", "png", "tif", "tiff"),
        "speech_enabled": True, "ocr_langs": "eng"}
    assert dict(profile.features) == {"records_enabled": False}
    with pytest.raises(TypeError):
        profile.texts["source_records"] = "changed"                       # read only


def test_the_application_reads_the_texts_from_the_profile():
    from backend.features.chat import answer, records, scopes, sources
    texts = settings.profile.texts
    assert sources.KNOWLEDGE_NAME == texts["source_knowledge"] and sources.RECORDS_NAME == texts["source_records"]
    assert sources.MY_DOCUMENTS_NAME == texts["source_my_documents"]
    assert scopes.NOT_FOUND_ALL == answer.NOT_FOUND == texts["not_found_all"]
    assert records.NOT_CONNECTED == texts["records_not_connected"] and records.NO_MATCH == texts["records_no_match"]


# ------------------------------------------------------------------ a profile that is wrong

def test_a_valid_profile_of_another_department_loads(tmp_path):
    text = changed('id = "safety"', 'id = "hr"').replace('name = "Safety Assistant"', 'name = "HR Assistant"')
    profile = load_profile("hr", write(tmp_path, text, "hr"))
    assert profile.name == "HR Assistant" and profile.file.parent.name == "hr"


@pytest.mark.parametrize("old,new,message", [
    ('name = "Safety Assistant"\n', "", "missing key [identity] name"),
    ('source_records = "Database records"\n', "", "missing key [texts] source_records"),
    ("[features]\n", "[other]\n", "unknown section [other]"),
    ("[features]\n", "[other]\n", "missing section [features]"),
    ("chat_keep_months = 2", 'chat_keep_months = "2"', "[settings] chat_keep_months must be a whole number"),
    ("chat_keep_months = 2", "chat_keep_months = true", "[settings] chat_keep_months must be a whole number"),
    ("audit_keep_months = 2", "audit_keep_months = 0", "[settings] audit_keep_months must be at least 1"),
    ("followup_suggestions = 3", "followup_suggestions = 9", "[settings] followup_suggestions must be from 0 to 5"),
    ('answer_language = "english"', 'answer_language = "klingon"', "[settings] answer_language must be one of"),
    ("speech_enabled = true", 'speech_enabled = "yes"', "[settings] speech_enabled must be true or false"),
    ('"pdf", "docx"', '"pdf", "exe"', "unknown file type(s) exe"),
    ('source_records = "Database records"', 'source_records = " "', "[texts] source_records must be a text"),
    ("max_upload_mb = 50", "max_upload_mb = 50\nmax_uploadmb = 5", "unknown key [settings] max_uploadmb"),
    ('id = "safety"', 'id = "hr"', "the folder is 'safety'"),
    ("[features]", "[features", "cannot be read"),
])
def test_a_wrong_profile_is_refused_with_the_file_and_the_key(tmp_path, old, new, message):
    with pytest.raises(ProfileError) as error:
        load_profile("safety", write(tmp_path, changed(old, new)))
    assert message in str(error.value) and "profile.toml" in str(error.value)


def test_every_problem_is_reported_at_once(tmp_path):
    text = changed("chat_keep_months = 2", "chat_keep_months = 0").replace('ocr_langs = "eng"', "ocr_language = 1")
    with pytest.raises(ProfileError) as error:
        load_profile("safety", write(tmp_path, text))
    for part in ("chat_keep_months", "unknown key [settings] ocr_language", "missing key [settings] ocr_langs"):
        assert part in str(error.value)


def test_a_missing_profile_and_a_bad_id_are_refused(tmp_path):
    with pytest.raises(ProfileError, match="not found"):
        load_profile("medical", tmp_path)
    for bad in ("../safety", "Safety", "", "a" * 40):
        with pytest.raises(ProfileError, match="not a profile id"):
            load_profile(bad, tmp_path)


# ------------------------------------------------------------------ .env overrides settings, never texts

def test_without_a_line_in_env_the_profile_decides():
    profile = load_profile("safety", BACKEND / "profiles")
    values, overridden = effective_settings(profile, {})
    assert overridden == [] and values == {**profile.settings, **profile.features}
    values, overridden = effective_settings(profile, {"CHAT_KEEP_MONTHS": "", "MAX_UPLOAD_MB": "  "})
    assert overridden == [] and values["chat_keep_months"] == 2 and values["max_upload_mb"] == 50


def test_a_value_in_env_wins_over_the_profile():
    profile = load_profile("safety", BACKEND / "profiles")
    environment = {"CHAT_KEEP_MONTHS": "7", "USER_UPLOAD_DAYS": "9", "MAX_UPLOAD_MB": "10", "ANSWER_LANGUAGE": "Same_As_Question",
                   "SPEECH_ENABLED": "false", "RECORDS_ENABLED": "yes", "OCR_LANGS": "eng+urd",
                   "ALLOWED_UPLOAD_TYPES": "PDF, .docx", "SOURCE_KNOWLEDGE": "ignored"}
    values, overridden = effective_settings(profile, environment)
    assert values["chat_keep_months"] == 7 and values["user_upload_days"] == 9 and values["max_upload_mb"] == 10
    assert values["answer_language"] == "same_as_question" and values["speech_enabled"] is False
    assert values["records_enabled"] is True and values["ocr_langs"] == "eng+urd"
    assert values["allowed_upload_types"] == ("pdf", "docx") and values["audit_keep_months"] == 2
    assert set(overridden) == set(environment) - {"SOURCE_KNOWLEDGE"}
    assert {key for key, _, _ in OVERRIDES.values()} == set(profile.settings) | set(profile.features)


def started(**environment) -> tuple[int, str]:
    """The settings as a new process reads them (as at the start of the server)."""
    code = ("from backend.core.config import settings as s; print(s.profile.id, s.profile.name, '|', s.chat_keep_months, "
            "s.user_upload_days, s.records_enabled)")
    result = subprocess.run([sys.executable, "-c", code], cwd=ROOT, capture_output=True, text=True, encoding="utf-8",
                            env={**os.environ, "PYTHONIOENCODING": "utf-8", **environment})
    return result.returncode, result.stdout + result.stderr


def test_the_start_uses_the_chosen_profile_and_says_what_env_overrides(tmp_path):
    text = changed('id = "safety"', 'id = "hr"').replace('name = "Safety Assistant"', 'name = "HR Assistant"')
    folder = write(tmp_path, text.replace("user_upload_days = 5", "user_upload_days = 8"), "hr")
    code, out = started(DEPARTMENT_PROFILE="hr", PROFILES_DIR=str(folder), CHAT_KEEP_MONTHS="6", USER_UPLOAD_DAYS="")
    assert code == 0 and out.strip().splitlines()[-1] == "hr HR Assistant | 6 8 False", out
    [line] = [l for l in out.splitlines() if l.startswith("[profile]")]
    assert "'hr'" in line and "CHAT_KEEP_MONTHS" in line and "USER_UPLOAD_DAYS" not in line


def test_a_wrong_profile_stops_the_start_with_a_clear_message(tmp_path):
    folder = write(tmp_path, changed("max_upload_mb = 50\n", ""))
    code, out = started(PROFILES_DIR=str(folder))
    assert code != 0 and "missing key [settings] max_upload_mb" in out and str(folder / "safety" / "profile.toml") in out


# ------------------------------------------------------------------ GET /api/profile

PUBLIC = {
    "id": "safety",
    "name": "Safety Assistant",
    "description": "Offline AI assistant for the safety management system",
    "sources": {"knowledge": "Policies / SOPs / Regulations / Directives", "my_documents": "My documents",
                "records": "Database records"},
    "texts": {"records_not_connected": "The database records are not connected yet."},
    "features": {"records_enabled": False},
}


def test_the_profile_is_public_and_holds_only_the_display_fields(anon):
    response = anon.get("/api/profile")
    assert response.status_code == 200 and response.json() == PUBLIC          # exactly these fields, nothing else


def test_the_feature_switches_are_the_effective_ones_and_nothing_else_changes(anon, monkeypatch):
    for name, value in (("records_enabled", True), ("max_upload_mb", 3), ("chat_keep_months", 9)):
        monkeypatch.setattr(settings, name, value)                            # as a line in backend/.env would
    body = anon.get("/api/profile")
    assert body.json() == {**PUBLIC, "features": {"records_enabled": True}}   # the switch follows; limits never appear
    for secret in (settings.jwt_secret, settings.pg_database, str(settings.archive_dir), settings.user_uploads_dir):
        assert secret not in body.text
