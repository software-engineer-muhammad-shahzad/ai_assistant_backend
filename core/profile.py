"""The department profile: everything that makes this instance the assistant of one department.

    profiles/<DEPARTMENT_PROFILE>/profile.toml      (see profiles/README.md and docs/department_profiles.md)

load_profile() reads and checks the file; core/config.py calls it once, when the application starts, and stores the
result in settings.profile. A profile that is incomplete or wrong stops the start with a message that names the file and
the key. A profile holds no secrets and no personal or confidential data.

The [settings] and [features] of a profile are defaults: a value in backend/.env (or the environment) overrides them.
The [texts] can only come from the profile.

This module imports nothing else of the application (config imports it).
"""
from __future__ import annotations

import re
import tomllib
from dataclasses import dataclass
from pathlib import Path
from types import MappingProxyType
from typing import Mapping

FILE_NAME = "profile.toml"
DEFAULT_PROFILE = "safety"
PROFILE_ID = re.compile(r"[a-z][a-z0-9_-]{0,31}")
ANSWER_LANGUAGES = ("english", "same_as_question")
# the file types the application can read; a profile may allow all of them or fewer
UPLOAD_TYPES = ("pdf", "docx", "pptx", "xlsx", "csv", "txt", "jpg", "jpeg", "png", "tif", "tiff")


class ProfileError(RuntimeError):
    """The profile cannot be used. The message names the file and the key."""


@dataclass(frozen=True)
class Profile:
    id: str
    name: str                       # the display name, e.g. "Safety Assistant"
    description: str
    texts: Mapping[str, str]
    settings: Mapping[str, object]
    features: Mapping[str, bool]
    file: Path


# ------------------------------------------------------------------ what a profile must contain

def _text(value) -> str | None:
    return None if isinstance(value, str) and value.strip() else "must be a text that is not empty"


def _flag(value) -> str | None:
    return None if isinstance(value, bool) else "must be true or false"


def _number(lowest: int, highest: int | None = None):
    def check(value) -> str | None:
        if isinstance(value, bool) or not isinstance(value, int):
            return "must be a whole number"
        if value < lowest or (highest is not None and value > highest):
            return f"must be at least {lowest}" if highest is None else f"must be from {lowest} to {highest}"
        return None
    return check


def _one_of(*choices: str):
    return lambda value: None if value in choices else f"must be one of: {', '.join(choices)}"


def _upload_types(value) -> str | None:
    if not isinstance(value, list) or not value or not all(isinstance(v, str) for v in value):
        return "must be a list of file types, for example [\"pdf\", \"docx\"]"
    unknown = [v for v in value if v not in UPLOAD_TYPES]
    if unknown:
        return f"unknown file type(s) {', '.join(unknown)} (possible: {', '.join(UPLOAD_TYPES)})"
    return None


SCHEMA = {
    "identity": {"id": _text, "name": _text, "description": _text},
    "texts": {key: _text for key in (
        "source_knowledge", "source_my_documents", "source_records",
        "not_found_single", "not_found_selected", "not_found_knowledge", "not_found_mine", "not_found_all",
        "records_not_connected", "records_no_match")},
    "settings": {
        "chat_keep_months": _number(1),
        "audit_keep_months": _number(1),
        "user_upload_days": _number(1),
        "chat_attachment_days": _number(1),
        "answer_language": _one_of(*ANSWER_LANGUAGES),
        "followup_suggestions": _number(0, 5),
        "max_upload_mb": _number(1),
        "allowed_upload_types": _upload_types,
        "speech_enabled": _flag,
        "ocr_langs": _text,
    },
    "features": {"records_enabled": _flag},
}


def load_profile(profile_id: str, profiles_dir: Path | str) -> Profile:
    """Read profiles_dir/profile_id/profile.toml. Raises ProfileError with every problem found."""
    if not PROFILE_ID.fullmatch(profile_id):
        raise ProfileError(f"DEPARTMENT_PROFILE '{profile_id}' is not a profile id (small letters, digits, - and _)")
    path = Path(profiles_dir) / profile_id / FILE_NAME
    try:
        data = tomllib.loads(path.read_text(encoding="utf-8-sig"))
    except FileNotFoundError:
        raise ProfileError(f"Department profile not found: {path} (DEPARTMENT_PROFILE / PROFILES_DIR)") from None
    except (OSError, UnicodeDecodeError, tomllib.TOMLDecodeError) as exc:
        raise ProfileError(f"Department profile {path} cannot be read: {exc}") from None

    problems: list[str] = []
    for section in data:
        if section not in SCHEMA:
            problems.append(f"unknown section [{section}]")
    for section, keys in SCHEMA.items():
        values = data.get(section)
        if not isinstance(values, dict):
            problems.append(f"missing section [{section}]")
            continue
        problems += [f"unknown key [{section}] {key}" for key in values if key not in keys]
        for key, check in keys.items():
            if key not in values:
                problems.append(f"missing key [{section}] {key}")
            elif problem := check(values[key]):
                problems.append(f"[{section}] {key} {problem}")
    if not problems and data["identity"]["id"] != profile_id:
        problems.append(f"[identity] id is '{data['identity']['id']}', but the folder is '{profile_id}'")
    if problems:
        raise ProfileError(f"Department profile {path} is not valid:\n  " + "\n  ".join(problems))

    settings = dict(data["settings"])
    settings["allowed_upload_types"] = tuple(settings["allowed_upload_types"])
    identity = data["identity"]
    return Profile(id=identity["id"], name=identity["name"], description=identity["description"],
                   texts=MappingProxyType(dict(data["texts"])), settings=MappingProxyType(settings),
                   features=MappingProxyType(dict(data["features"])), file=path)


# ------------------------------------------------------------------ .env overrides the settings

def _flag_value(text: str) -> bool:
    return text.strip().lower() in ("1", "true", "yes", "on")


def _list_value(text: str) -> tuple[str, ...]:
    return tuple(part.strip().lower().lstrip(".") for part in text.split(",") if part.strip())


# name in .env -> (setting, how its text is read, whether an EMPTY line also overrides)
OVERRIDES = {
    "CHAT_KEEP_MONTHS": ("chat_keep_months", int, False),
    "AUDIT_KEEP_MONTHS": ("audit_keep_months", int, False),
    "USER_UPLOAD_DAYS": ("user_upload_days", int, False),
    "CHAT_ATTACHMENT_DAYS": ("chat_attachment_days", int, False),
    "ANSWER_LANGUAGE": ("answer_language", lambda t: t.strip().lower(), True),
    "FOLLOWUP_SUGGESTIONS": ("followup_suggestions", int, False),
    "MAX_UPLOAD_MB": ("max_upload_mb", int, False),
    "ALLOWED_UPLOAD_TYPES": ("allowed_upload_types", _list_value, False),
    "SPEECH_ENABLED": ("speech_enabled", lambda t: t.strip().lower() in ("1", "true", "yes"), True),
    "OCR_LANGS": ("ocr_langs", str, True),
    "RECORDS_ENABLED": ("records_enabled", _flag_value, True),
}


def effective_settings(profile: Profile, environment: Mapping[str, str]) -> tuple[dict, list[str]]:
    """The settings of the application: the profile's values, replaced by those set in .env / the environment.
    Returns (values, the names that came from .env / the environment)."""
    values = {**profile.settings, **profile.features}
    overridden = []
    for name, (key, read, empty_counts) in OVERRIDES.items():
        text = environment.get(name)
        if text is None or (not text.strip() and not empty_counts):
            continue
        values[key] = read(text)
        overridden.append(name)
    return values, overridden
