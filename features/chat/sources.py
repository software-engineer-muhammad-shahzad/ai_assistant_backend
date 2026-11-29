"""The "Search in" selection of a chat: exactly which sources the chatbot may search. The user's selection decides; nothing
is guessed from the words of the question.

    {"knowledge":  {"mode": "all" | "selected" | "none", "doc_ids": [...]},
     "my_uploads": {"mode": "all" | "selected" | "none", "doc_ids": [...]},
     "records": false}

* knowledge  = the READY knowledge documents; my_uploads = the user's own READY, not expired uploads (including the
  files attached with the paperclip).
* The selection is checked on every request: a selected document must exist, be READY and not expired, and an upload must
  belong to the current user. Anything else is refused with ONE message (no hint whether another user's file exists).
* build_plan() turns the selection into a Plan: the allowed-document filter used by BOTH the vector and the keyword search,
  the text shown as "Searched in: ...", and what kind of request it is (a normal question, or a whole-document task).
* Words in the question never change the selection; suggest() can only offer a different one ("Search only <file>?").
"""
from __future__ import annotations

from dataclasses import dataclass, field

from fastapi import HTTPException
from pydantic import BaseModel, Field

from backend.core.timeutil import utcnow
from backend.core.config import settings
from backend.features.chat import scopes
from backend.storage import storage

KNOWLEDGE, MY_UPLOADS = "knowledge", "my_uploads"
MAX_SELECTED = 500            # documents in one selection
MAX_WHOLE_DOCS = 5            # documents that can be summarized in one request
# what users see for the sources, from the department profile (the code names stay "knowledge" and "my_uploads")
KNOWLEDGE_NAME = settings.profile.texts["source_knowledge"]
MY_DOCUMENTS_NAME = settings.profile.texts["source_my_documents"]
RECORDS_NAME = settings.profile.texts["source_records"]
TITLES = {KNOWLEDGE: KNOWLEDGE_NAME, MY_UPLOADS: MY_DOCUMENTS_NAME}

NOT_AVAILABLE = "One of the selected documents is not available (it may have expired or been removed)."
NOTHING_SELECTED = "Select at least one source."
NEED_DOCUMENTS = ("To summarize or extract from documents, choose the document or documents in “Search in” first "
                  "(up to %d).")


class Part(BaseModel):
    mode: str = Field(default="none", pattern="^(all|selected|none)$")
    doc_ids: list[int] = Field(default_factory=list, max_length=MAX_SELECTED)


class SourcesBody(BaseModel):
    """The `sources` field of POST /api/chat."""
    knowledge: Part = Field(default_factory=lambda: Part(mode="all"))
    my_uploads: Part = Field(default_factory=lambda: Part(mode="all"))
    records: bool = False


DEFAULT = {"knowledge": {"mode": "all", "doc_ids": []}, "my_uploads": {"mode": "all", "doc_ids": []}, "records": False}


def normalized(raw: dict | None) -> dict:
    """The selection with every part complete. "selected" with no documents is the same as "none"."""
    raw = raw or DEFAULT
    out: dict = {"records": bool(raw.get("records", False))}
    for key in (KNOWLEDGE, MY_UPLOADS):
        part = raw.get(key) or {}
        mode = part.get("mode", "none")
        ids = list(dict.fromkeys(int(i) for i in part.get("doc_ids", [])))
        if mode == "selected" and not ids:
            mode = "none"
        out[key] = {"mode": mode if mode in ("all", "selected", "none") else "none",
                    "doc_ids": ids if mode == "selected" else []}
    return out


def _check(selection: dict, user_name: str) -> dict[int, str]:
    """Refuse documents the user may not search. Returns {doc_id: file_name} of the explicitly selected ones."""
    now = utcnow()
    names: dict[int, str] = {}
    for key, source_type, owner in ((KNOWLEDGE, "KNOWLEDGE", None), (MY_UPLOADS, "USER_UPLOAD", user_name)):
        ids = selection[key]["doc_ids"]
        if ids:
            if storage().documents.valid_ids(ids, source_type, owner, now) != set(ids):
                raise HTTPException(status_code=422, detail=NOT_AVAILABLE)
            names.update(storage().documents.names_of(ids))
    return names


def check_selection(user_name: str, raw: dict | None) -> dict:
    """The normalized selection after the access check (422 when a document is not available). It may select nothing."""
    selection = normalized(raw)
    _check(selection, user_name)
    return selection


def sanitize(selection: dict | None, user_name: str) -> tuple[dict, int]:
    """For a reopened chat: the saved selection without the documents that are gone. Returns (selection, how many)."""
    selection = normalized(selection)
    now = utcnow()
    dropped = 0
    for key, source_type, owner in ((KNOWLEDGE, "KNOWLEDGE", None), (MY_UPLOADS, "USER_UPLOAD", user_name)):
        ids = selection[key]["doc_ids"]
        if ids:
            ok = storage().documents.valid_ids(ids, source_type, owner, now)
            dropped += len(ids) - len(ok)
            selection[key]["doc_ids"] = [i for i in ids if i in ok]
            if not selection[key]["doc_ids"]:
                selection[key]["mode"] = "none"
    return selection, dropped


def _label(selection: dict, names: dict[int, str]) -> str:
    parts = []
    for key in (KNOWLEDGE, MY_UPLOADS):
        part = selection[key]
        if part["mode"] == "all":
            parts.append(TITLES[key])
        elif part["mode"] == "selected":
            files = [names.get(i, "?") for i in part["doc_ids"]]
            parts.append(f"{TITLES[key]}: " + (", ".join(files) if len(files) <= 2 else f"{len(files)} documents"))
    if selection["records"]:
        parts.append(RECORDS_NAME)
    return " + ".join(parts)


@dataclass
class Plan:
    selection: dict = field(default_factory=lambda: normalized(None))
    label: str = f"{KNOWLEDGE_NAME} + {MY_DOCUMENTS_NAME}"
    files: list[dict] = field(default_factory=list)       # the explicitly selected documents: doc_id, file_name, source
    task: str | None = None                                # a whole-document task (summary, key_points, key_facts, quotes)
    suggestion: dict | None = None
    blocked: str | None = None
    message: str | None = None

    @property
    def records(self) -> bool:
        return bool(self.selection["records"])

    @property
    def has_documents(self) -> bool:
        return any(self.selection[k]["mode"] != "none" for k in (KNOWLEDGE, MY_UPLOADS))

    @property
    def filter(self) -> dict:
        """The allowed-document filter for the storage layer (the same one for the vector and the keyword search)."""
        def part(key: str):
            mode = self.selection[key]["mode"]
            return "all" if mode == "all" else self.selection[key]["doc_ids"] if mode == "selected" else None
        return {"knowledge": part(KNOWLEDGE), "uploads": part(MY_UPLOADS)}

    @property
    def single_document(self) -> bool:
        return len(self.files) == 1 and not any(self.selection[k]["mode"] == "all" for k in (KNOWLEDGE, MY_UPLOADS))

    @property
    def kind(self) -> str:
        """single | knowledge | mine | all | selected: decides the 'not found' wording."""
        k, m = self.selection[KNOWLEDGE]["mode"], self.selection[MY_UPLOADS]["mode"]
        if self.single_document:
            return "single"
        if k == "all" and m == "all":
            return "all"
        if k == "all" and m == "none":
            return "knowledge"
        if m == "all" and k == "none":
            return "mine"
        return "selected"

    @property
    def not_found(self) -> str:
        return {"single": scopes.NOT_FOUND_SINGLE, "knowledge": scopes.NOT_FOUND_KNOWLEDGE, "mine": scopes.NOT_FOUND_MINE,
                "all": scopes.NOT_FOUND_ALL, "selected": scopes.NOT_FOUND_SELECTED}[self.kind]

    def saved(self) -> dict:
        """What is stored with each message: the exact selection and the text shown as "Searched in"."""
        return {**self.selection, "label": self.label}

    def event(self) -> dict:
        return {"type": "scope", "label": self.label, "selection": self.selection,
                "files": [f["file_name"] for f in self.files], "task": self.task, "suggestion": self.suggestion}


def build_plan(user_name: str, raw: dict | None, question: str, task: str | None = None,
               attached: dict | None = None) -> Plan:
    """Check the selection and decide how the question is answered. 422 for an unavailable document or no source.

    `attached` is the file attached in the chat (doc_id, file_name) or None: only used to make a suggestion."""
    selection = normalized(raw)
    names = _check(selection, user_name)
    if not selection["records"] and not any(selection[k]["mode"] != "none" for k in (KNOWLEDGE, MY_UPLOADS)):
        raise HTTPException(status_code=422, detail=NOTHING_SELECTED)
    plan = Plan(selection=selection, label=_label(selection, names))
    for key in (KNOWLEDGE, MY_UPLOADS):
        if selection[key]["mode"] == "selected":
            plan.files += [{"doc_id": i, "file_name": names[i], "source": key} for i in selection[key]["doc_ids"]]

    explicit = bool(plan.files) and not any(selection[k]["mode"] == "all" for k in (KNOWLEDGE, MY_UPLOADS))
    wanted = task if task in scopes.TASKS else scopes.detect_task(question)
    if wanted and explicit:                       # a whole-document request needs chosen documents
        plan.task = wanted
        if len(plan.files) > MAX_WHOLE_DOCS:
            plan.blocked, plan.message = "too_many", NEED_DOCUMENTS % MAX_WHOLE_DOCS
    plan.suggestion = suggest(question, selection, attached)
    return plan


def suggest(question: str, selection: dict, attached: dict | None) -> dict | None:
    """A DIFFERENT selection the question's words point to ("Search only <file>?"). It is only offered; the user's
    selection is what is used for this question."""
    about = scopes.words_about(question, has_document=attached is not None)
    if about == scopes.THIS_DOC and attached is not None:
        only = {"knowledge": {"mode": "none", "doc_ids": []},
                "my_uploads": {"mode": "selected", "doc_ids": [attached["doc_id"]]}, "records": False}
        if normalized(selection) != normalized(only):
            return {"message": f"Search only “{attached['file_name']}”?", "sources": only}
    elif about == scopes.MY_UPLOADS and selection[KNOWLEDGE]["mode"] != "none":
        return {"message": f"Search only {MY_DOCUMENTS_NAME}?",
                "sources": {"knowledge": {"mode": "none", "doc_ids": []}, "my_uploads": {"mode": "all", "doc_ids": []},
                            "records": False}}
    elif about == scopes.KNOWLEDGE and selection[MY_UPLOADS]["mode"] != "none":
        return {"message": f"Search only {KNOWLEDGE_NAME}?",
                "sources": {"knowledge": {"mode": "all", "doc_ids": []}, "my_uploads": {"mode": "none", "doc_ids": []},
                            "records": False}}
    return None
