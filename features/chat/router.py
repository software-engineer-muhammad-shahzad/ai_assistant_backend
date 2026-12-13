"""POST /api/chat - streaming RAG answer.

Request body:
    {"message": "What is the hierarchy of controls?", "session_id": 12}

`session_id` is the saved chat to continue; leave it out to start a new chat (one is created and its id is
sent back in the first event). The conversation so far comes from the SAVED messages of that chat (the last 6),
never from the browser. The question and the cleaned answer are saved when the answer ends (also after Stop).
A `history` list in the body is accepted for old clients and ignored.

Where the question is searched is decided ONLY by the user's "Search in" selection, sent as `sources`
({knowledge: {mode, doc_ids}, my_uploads: {mode, doc_ids}, records}; see features/chat/sources.py). Without `sources` the
selection saved with the chat is used (a new chat: Knowledge base all + My documents all). The selection is checked on every
request (another user's file, a document that is not READY or expired: 422) and saved with the chat and each message.
`attached_file_name` is the user's own upload attached with the paperclip (it is linked to the chat, so it is deleted with it);
`task` (summary / key_points / key_facts / quotes) is a quick action for the selected document(s).

Response: newline-delimited JSON (media type application/x-ndjson). Every line
is one event: session, sources, token (many), followups (optional), then done, or error. See backend/features/chat/answer.py.

The route is `async` only to be able to notice when the browser stops (Stop
button / closed tab). The blocking work (database, Ollama) runs in worker threads.
"""
from __future__ import annotations

import json
import time
from collections.abc import AsyncIterator
from typing import Literal

import anyio
from fastapi import APIRouter, Depends, HTTPException, Request
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field

from backend.features.audit.service import audit
from backend.features.auth.deps import get_current_user
from backend.core.config import settings
from backend.core.http import db_call
from backend.core.timeutil import utcnow
from backend.features.chat import history as chat_history
from backend.features.chat import scopes, suggest
from backend.features.chat import sources as source_selection
from backend.features.chat.answer import NOT_FOUND, stream_answer, wants_suggestions
from backend.storage import storage
from backend.features.users.models import User

router = APIRouter(tags=["chat"])


class ChatTurn(BaseModel):
    role: Literal["user", "assistant"]
    content: str = Field(max_length=20_000)


class ChatRequest(BaseModel):
    message: str = Field(min_length=1, max_length=4000)
    session_id: int | None = None                                   # the saved chat to continue (None = a new chat)
    sources: source_selection.SourcesBody | None = None             # None = the selection saved with the chat
    task: Literal["summary", "key_points", "key_facts", "quotes"] | None = None
    attached_file_name: str | None = Field(default=None, max_length=500)       # the file attached in this chat
    history: list[ChatTurn] = Field(default_factory=list, max_length=50)   # ignored: the saved messages are used


def _line(event: dict) -> str:
    return json.dumps(event, ensure_ascii=False) + "\n"


async def _events(request: ChatRequest, user: User, http: Request, session_id: int, title: str,
                  history: list[dict], plan: source_selection.Plan, shown: list[str] | None = None) -> AsyncIterator[str]:
    started = time.perf_counter()
    asked_at = utcnow()
    answer = ""                # the cleaned answer (tokens, replaced by final_answer when there is one)
    saved_sources: list[dict] = []
    saved_followups: list[str] = []
    searched_as: str | None = None   # the English meaning of an Urdu / mixed question (shown to the user, as before)
    search_used: str | None = None   # the question the search received when it is not the typed one (saved, never shown)
    number_check: dict | None = None     # a number mismatch of the answer (saved with it, never shown)
    sources: list[dict] = []
    translation: dict = {}     # set for Urdu / mixed questions
    suggested = 0              # number of follow-up questions sent
    outcome = {"success": False, "error": "stopped before the answer finished"}
    # a normal (blocking) generator; the user's own chat files are searched too
    events = stream_answer(request.message, history, owner_user=user.username, plan=plan, shown=shown)
    message_id: int | None = None         # the saved question
    answer_id: int | None = None          # the saved answer (the suggestions are added to it when they arrive)
    saved = False                         # the turn is saved BEFORE the last event, so the browser can learn the answer's id
    finished = object()
    try:
        yield _line({"type": "session", "session_id": session_id, "title": title,
                     "attached": chat_history.attachment_state(user.username, request.attached_file_name),
                     "sources": plan.selection})
        while True:
            # Each step runs in a worker thread so the server stays responsive.
            event = await anyio.to_thread.run_sync(next, events, finished)
            if event is finished:
                break
            kind = event.get("type")
            if kind == "search_used":              # internal: saved with the answer, not sent to the browser
                search_used = event.get("text")
                continue
            if kind == "number_check":             # internal, like search_used
                number_check = event.get("record")
                continue
            if kind == "token":
                answer += event.get("text", "")
            elif kind == "final_answer":
                answer = event.get("text", "")
            elif kind == "query":
                searched_as = event.get("english")
            if event.get("type") == "query":
                translation = {"question_language": event.get("language"),
                               "translation_ms": event.get("translation_ms")}
            elif event.get("type") == "sources":
                saved_sources = event.get("sources", [])
                sources = [{"file_name": s.get("file_name"), "page": s.get("page_number", s.get("page"))}
                           for s in event.get("sources", [])]
            elif event.get("type") == "followups":
                saved_followups = list(event.get("questions", []))
                suggested = len(saved_followups)
                if saved and answer_id is not None and saved_followups:      # the answer is already saved: add them to it
                    try:
                        await anyio.to_thread.run_sync(lambda: storage().chats.set_followups(session_id, answer_id, saved_followups))
                    except Exception as exc:                                  # the answer and the chat are not affected
                        print(f"[chat] WARNING: the suggestions could not be saved: {exc}", flush=True)
            elif event.get("type") == "done":
                outcome = {"success": True}
                message_id, answer_id, found = await anyio.to_thread.run_sync(lambda: _save(
                    session_id, request.message, asked_at, answer, searched_as, saved_sources, saved_followups, plan, search_used,
                    number_check))
                saved = True
                if answer_id is not None:
                    from_passages = found and any(s.get("chunk_id") is not None for s in saved_sources)
                    left = settings.more_suggestions_max_rounds if from_passages else 0
                    yield _line({"type": "saved", "message_id": answer_id, "more_left": left,
                                 "suggesting": from_passages and wants_suggestions(answer)})
            elif event.get("type") == "error":
                outcome = {"success": False, "error": str(event.get("message"))[:300]}
            yield _line(event)
    except Exception as exc:  # last safety net: always end with a clear event
        outcome = {"success": False, "error": f"Unexpected error: {exc}"[:300]}
        yield _line({"type": "error", "message": f"Unexpected error: {exc}"})
    finally:
        # Runs when the answer ends AND when the browser disconnects (Stop button).
        # Closing the generator closes the Ollama stream, so the model stops
        # generating and frees the CPU.
        events.close()
        # Record the question (also when the user pressed Stop). Shielded so a
        # cancelled request still writes the row.
        with anyio.CancelScope(shield=True):
            if not saved:
                message_id = (await anyio.to_thread.run_sync(lambda: _save(
                    session_id, request.message, asked_at, answer, searched_as, saved_sources, saved_followups, plan, search_used,
                    number_check)))[0]
            # The audit row only refers to the saved question (the text is in chat_messages, or in the archive).
            await anyio.to_thread.run_sync(lambda: audit(
                http, user, "CHAT_QUESTION", "CHAT", None, outcome["success"],
                {"session_id": session_id, "message_id": message_id, "question_length": len(request.message),
                 "source_count": len(sources),
                 "response_ms": round((time.perf_counter() - started) * 1000), **translation,
                 **({"followups": suggested} if suggested else {}),
                 **({"error": outcome["error"]} if "error" in outcome else {})},
            ))
        print("[chat] stream ended", flush=True)


def _save(session_id: int, question: str, asked_at, answer: str, searched_as: str | None,
          sources: list[dict], followups: list[str], plan: source_selection.Plan,
          search_used: str | None = None, number_check: dict | None = None) -> tuple[int | None, int | None, bool]:
    """Save the question and the answer. Returns (the id of the saved question, the id of the saved answer, answer found).
    A failure here is logged; the user has already seen the answer."""
    found = bool(sources) and not scopes.is_not_found(answer) and answer.strip() != NOT_FOUND
    try:
        question_id, answer_id = chat_history.save_turn_ids(session_id, question, asked_at, answer, searched_as, sources, followups,
                                                            found, settings.chat_model, plan.saved(), search_used, number_check)
        return question_id, answer_id, found
    except Exception as exc:
        print(f"[chat] the chat could not be saved: {exc}", flush=True)
        return None, None, found


@router.post("/chat")
async def chat(request: ChatRequest, http: Request, user: User = Depends(get_current_user)) -> StreamingResponse:
    if not request.message.strip():
        raise HTTPException(status_code=422, detail="message must not be empty.")
    # find (404 if it is not the user's) or create the saved chat, and read the conversation so far from it
    def prepare():
        if request.attached_file_name and chat_history.current_document(user.username, request.attached_file_name) is None:
            raise HTTPException(status_code=422, detail="That file is not one of your uploaded documents (or it has expired).")
        saved_selection, saved_attached = None, None
        if request.session_id is not None:                      # 404 when the chat is not the user's
            session = storage().chats.get_session(user.user_id, request.session_id)
            if session is None:
                raise HTTPException(status_code=404, detail=chat_history.NOT_FOUND)
            saved_selection, saved_attached = session["search_in"], session["attached_file_name"]
        document = chat_history.current_document(user.username, request.attached_file_name or saved_attached)
        attached_info = ({"doc_id": document["doc_id"], "file_name": document["file_name"]}
                         if document and document["status"] == "READY" else None)
        # the user's selection decides: checked BEFORE a chat is created (422 for an unavailable document / no source)
        plan = source_selection.build_plan(user.username, request.sources.model_dump() if request.sources else saved_selection,
                                           request.message, request.task, attached_info)
        sid, name, saved, attached = chat_history.start(user.user_id, request.message, request.session_id)
        if request.attached_file_name and request.attached_file_name != attached:
            chat_history.attach(user.user_id, user.username, sid, request.attached_file_name)     # the latest one wins
        storage().chats.set_search_in(user.user_id, sid, plan.selection)
        return sid, name, saved, plan

    session_id, title, history, plan = await anyio.to_thread.run_sync(lambda: db_call(prepare))
    # every suggestion already shown in this chat (a new suggestion never repeats one of them)
    shown = await anyio.to_thread.run_sync(lambda: suggest.shown_in_chat(storage().chats.messages(session_id)) if request.session_id else [])
    return StreamingResponse(
        _events(request, user, http, session_id, title, history, plan, shown),
        media_type="application/x-ndjson",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )
