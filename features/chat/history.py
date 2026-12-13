"""Saved chats: the rules around the storage (who owns a chat, titles, what is kept, clean-up).

All SQL is in the storage layer (storage/postgres/chats.py). A chat is only ever reached with the logged-in user's own id, so
another user's chat looks like one that does not exist (404)."""
from __future__ import annotations

from datetime import datetime

from fastapi import HTTPException

from backend.core.config import settings
from backend.core.timeutil import iso, utcnow
from backend.features.archives import files as archive_files
from backend.features.chat.sources import sanitize as sources_sanitize
from backend.features.feedback import service as feedback
from backend.storage import storage

HISTORY_MESSAGES = 6          # how many saved messages go to the model as the conversation so far
TITLE_CHARS = 60
NOT_FOUND = "Chat not found."


def title_for(question: str) -> str:
    """The first ~60 characters of the first question (one line)."""
    text = " ".join(question.split())
    return text if len(text) <= TITLE_CHARS else text[:TITLE_CHARS].rstrip() + "…"


def start(user_id: int, question: str, session_id: int | None) -> tuple[int, str, list[dict], str | None]:
    """Find the user's chat (404 when it is not theirs) or create one for a new chat.
    Returns (session_id, title, the last saved messages as {"role", "content"} for the model, the file attached
    in this chat or None)."""
    chats = storage().chats
    if session_id is None:
        title = title_for(question)
        return chats.create_session(user_id, title, utcnow()), title, [], None
    session = chats.get_session(user_id, session_id)
    if session is None:
        raise HTTPException(status_code=404, detail=NOT_FOUND)
    saved = chats.recent_messages(session_id, HISTORY_MESSAGES)
    history = [{"role": m["role"], "content": m["content"]} for m in saved if (m["content"] or "").strip()]
    return session_id, session["title"], history, session["attached_file_name"]


def current_document(owner: str, file_name: str | None) -> dict | None:
    """The user's own upload with that name, or None when there is none or it has expired."""
    if not file_name:
        return None
    row = storage().documents.find_own_by_name(owner, file_name)
    if row is None or (row["expires_at"] is not None and row["expires_at"] <= utcnow()):
        return None
    return row


def attach(user_id: int, owner: str, session_id: int, file_name: str | None) -> None:
    """Attach one of the user's own uploads to a chat (None = detach). 404 / 422 when it cannot be done."""
    if file_name is not None and current_document(owner, file_name) is None:
        raise HTTPException(status_code=422, detail="That file is not one of your uploaded documents (or it has expired).")
    if not storage().chats.set_attached(user_id, session_id, file_name):
        raise HTTPException(status_code=404, detail=NOT_FOUND)
    if file_name is not None:
        storage().documents.set_chat_session(owner, file_name, session_id)     # where a chat attachment came from


STATE_OF = {"READY": "ready", "PENDING": "reading", "PROCESSING": "reading", "FAILED": "failed"}


def attachment_state(owner: str, file_name: str | None) -> dict | None:
    """For the page: the attached file and whether it is ready / still being read / failed / expired."""
    if not file_name:
        return None
    row = current_document(owner, file_name)
    if row is None:
        return {"file_name": file_name, "state": "expired", "error": None}
    return {"file_name": file_name, "state": STATE_OF.get(row["status"], "failed"), "error": row["error_message"]}


def source_references(sources: list[dict]) -> list[dict]:
    """What is saved of a source: only where it came from (never the passage text: that is in the document)."""
    return [{"doc_id": s.get("doc_id"), "chunk_id": s.get("chunk_id"), "file_name": s.get("file_name"),
             "page_number": s.get("page", s.get("page_number")),
             **({"whole_document": True} if s.get("whole_document") else {})} for s in sources]


def save_turn_ids(session_id: int, question: str, asked_at: datetime, answer: str, search_query: str | None,
                  sources: list[dict], followups: list[str], answer_found: bool, model: str,
                  search_in: dict | None = None, search_used: str | None = None,
                  number_check: dict | None = None) -> tuple[int, int | None]:
    """Save the question and (if there is any text) the cleaned answer: no thinking text, no followups block.
    `search_query` (the English meaning of an Urdu / mixed question) goes with the question and is shown to the user.
    `search_used` (what the search really received, e.g. the rewritten follow-up) goes with the ANSWER and is never shown
    to normal users; the review of a thumbs-down answer can read it.
    `number_check` (a number mismatch of the answer, features/chat/number_guard.py) is stored with the answer the same way.
    Returns (the id of the saved question (the audit log refers to it), the id of the saved answer or None)."""
    chats = storage().chats
    question_id = chats.add_message(session_id, "user", question, asked_at, search_query=search_query,
                                    search_in=search_in)
    answer_id = None
    if answer.strip():
        answer_id = chats.add_message(session_id, "assistant", answer, utcnow(), used_sources=source_references(sources),
                                      other_sources=[], followups=followups or None, answer_found=answer_found, model=model,
                                      search_in=search_in, search_query=search_used)
        if number_check:
            try:
                chats.set_number_check(session_id, answer_id, number_check)
            except Exception as exc:          # e.g. sql/postgres/13_number_check.sql was not run yet: the chat is saved anyway
                print(f"[chat] WARNING: the number check could not be saved: {exc}", flush=True)
    return question_id, answer_id


def lookup_questions(message_ids: list[int]) -> dict[int, str]:
    """The text of saved questions: from the database, or for archived months from the archive files."""
    wanted = {int(i) for i in message_ids if i is not None}
    if not wanted:
        return {}
    found = {mid: m["content"] for mid, m in storage().chats.message_texts(sorted(wanted)).items()}
    if wanted - found.keys():
        found.update(archive_files.find_questions(wanted - found.keys()))
    return found


def _session_out(s: dict) -> dict:
    return {"id": s["session_id"], "title": s["title"], "created_at": iso(s["created_at"]),
            "updated_at": iso(s["updated_at"])}


SOURCE_PREVIEW_CHARS = 1200


def _source_out(ref: dict, texts: dict[int, str]) -> dict:
    """A saved source for the browser: the passage is read from the document's chunk (empty when it was removed)."""
    text = ref.get("text")
    if ref.get("whole_document"):
        text = "The whole document was read to write this answer."
    if text is None:
        text = " ".join((texts.get(ref.get("chunk_id")) or "").split())
        if len(text) > SOURCE_PREVIEW_CHARS:
            text = text[:SOURCE_PREVIEW_CHARS].rstrip() + "…"
    return {"file_name": ref.get("file_name"), "page": ref.get("page_number", ref.get("page")), "text": text}


def more_left(m: dict) -> int:
    """How many more times "What else can I ask?" may be used under this answer (0 = no button): only an answer that was
    found in the documents (it has passages to ask about) and still has rounds left."""
    if m["role"] != "assistant" or not m["answer_found"] or not [s for s in m["used_sources"] or [] if s.get("chunk_id") is not None]:
        return 0
    return max(0, settings.more_suggestions_max_rounds - int(m.get("more_rounds") or 0))


def _message_out(m: dict, texts: dict[int, str]) -> dict:
    return {"id": m["message_id"], "role": m["role"], "content": m["content"] or "",
            "search_query": m["search_query"], "sources": [_source_out(s, texts) for s in m["used_sources"] or []],
            "other_sources": m["other_sources"] or [], "followups": m["followups"] or [],
            "more_left": more_left(m), "answer_found": m["answer_found"], "model": m["model"], "created_at": iso(m["created_at"]),
            "search_in": m["search_in"], "searched_in": (m["search_in"] or {}).get("label")}


def list_chats(user_id: int, page: int, page_size: int) -> tuple[list[dict], int]:
    items, total = storage().chats.list_sessions(user_id, page, page_size)
    return [_session_out(s) for s in items], total


def get_chat(user_id: int, session_id: int, owner: str = "") -> dict:
    session = storage().chats.get_session(user_id, session_id)
    if session is None:
        raise HTTPException(status_code=404, detail=NOT_FOUND)
    messages = storage().chats.messages(session_id)
    chunk_ids = [s["chunk_id"] for m in messages for s in m["used_sources"] or [] if s.get("chunk_id") is not None]
    texts = storage().chunks.texts(chunk_ids) if chunk_ids else {}
    selection, dropped = sources_sanitize(session["search_in"], owner)
    ratings = feedback.for_chat(session_id, user_id)
    return {**_session_out(session),
            "messages": [{**_message_out(m, texts), "feedback": ratings.get(int(m["message_id"]))} for m in messages],
            "attached": attachment_state(owner, session["attached_file_name"]),
            "sources": selection, "sources_dropped": dropped}


def rename_chat(user_id: int, session_id: int, title: str) -> dict:
    if not storage().chats.rename_session(user_id, session_id, title):
        raise HTTPException(status_code=404, detail=NOT_FOUND)
    return _session_out(storage().chats.get_session(user_id, session_id))


def delete_chat(user_id: int, session_id: int) -> None:
    if not storage().chats.delete_session(user_id, session_id):
        raise HTTPException(status_code=404, detail=NOT_FOUND)
