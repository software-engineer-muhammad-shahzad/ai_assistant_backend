"""Suggested questions, written by their own short chat-model call AFTER the answer.

Why a separate call: the suggestions use a little randomness (SUGGESTION_TEMPERATURE, 0.7) so the same question asked again gets
slightly different ones, while the ANSWER call stays deterministic. The same function writes the normal suggestions under an answer
and the extra ones of the "What else can I ask?" button: both are written from the passages that were sent for that answer, in the
language of the answer, and never repeat a suggestion already shown in the chat (the model is told, and near-duplicates are
removed in code).

Nothing here can break a chat: a failure gives no suggestions (the answer is already shown)."""
from __future__ import annotations

import sys

from fastapi import HTTPException

from backend.core import budget, llm, prompts
from backend.core.config import settings
from backend.features.chat import followups, language
from backend.storage import storage

PARTS = prompts.sections("more_suggestions.txt", ("system", "user", "language-urdu", "language-english"))
MORE_COUNT = 3                 # new questions per click on "What else can I ask?"
ANSWER_CHARS = 700             # how much of the answer the model reads
TIMEOUT_SECONDS = 120.0


def _log(line: str) -> None:
    encoding = sys.stdout.encoding or "utf-8"
    print(line.encode(encoding, "replace").decode(encoding), flush=True)


def is_urdu(text: str) -> bool:
    return language.arabic_share(text) >= language.URDU_MIN


def build_messages(question: str, answer: str, contexts: list[str], exclude: list[str], n: int, urdu: bool) -> list[dict]:
    """The prompt. Passages are left out (the last first) until it fits the window."""
    shown = [e for e in exclude if e.strip()][-40:]
    avoid = ("Already suggested (do not repeat or rephrase any of these):\n" + "\n".join(f"- {e}" for e in shown) + "\n\n") if shown else ""
    rule = PARTS["language-urdu" if urdu else "language-english"]
    system = PARTS["system"].replace("{n}", str(n))
    limit = budget.prompt_limit(budget.reserve_tokens())
    passages = list(contexts)
    while True:
        context = "\n\n".join(f"[{i}] {t.strip()}" for i, t in enumerate(passages, start=1))
        user = (PARTS["user"].replace("{context}", context).replace("{question}", question.strip())
                .replace("{answer}", answer.strip()[:ANSWER_CHARS]).replace("{exclude}", avoid)
                .replace("{language}", rule).replace("{n}", str(n)))
        messages = [{"role": "system", "content": system}, {"role": "user", "content": user}]
        if len(passages) <= 1 or budget.estimate_messages(messages) <= limit:
            return messages
        passages.pop()


def generate(question: str, answer: str, contexts: list[str], exclude: list[str], n: int, urdu: bool) -> list[str]:
    """Up to n new questions (fewer, or none, when the model gives repeats). Raises when the model call fails."""
    if n <= 0 or not contexts:
        return []
    messages = build_messages(question, answer, contexts, exclude, n, urdu)
    raw = llm.chat_text(messages, {"temperature": settings.suggestion_temperature, "num_predict": 400 if urdu else 200},
                        timeout=TIMEOUT_SECONDS, no_think=True)
    return followups.clean_suggestions(raw.splitlines(), [question, *exclude], n)


def normal(question: str, answer: str, contexts: list[str], shown: list[str], urdu: bool) -> list[str]:
    """The suggestions under an answer (FOLLOWUP_SUGGESTIONS of them). A failure is logged and gives none."""
    try:
        found = generate(question, answer, contexts, shown, settings.followup_suggestions, urdu)
    except Exception as exc:
        _log(f"[chat] WARNING: the follow-up suggestions could not be written: {exc}")
        return []
    return found


# ------------------------------------------------------------------------ "What else can I ask?"

def shown_in_chat(messages: list[dict]) -> list[str]:
    """Every suggestion already shown in the chat, and every question the user asked."""
    out: list[str] = []
    for m in messages:
        out.extend(m.get("followups") or [])
        if m["role"] == "user" and (m.get("content") or "").strip():
            out.append(m["content"].strip())
    return out


def more(user_id: int, session_id: int, message_id: int) -> dict:
    """New suggestions for one answer, from the passages saved with it. Only the owner of the chat can do this (404 for
    anybody else's chat), at most MORE_SUGGESTIONS_MAX_ROUNDS times per answer (409 after that)."""
    from backend.features.chat import history           # (history imports sources; keep the import here to avoid a cycle)
    chats = storage().chats
    if chats.get_session(user_id, session_id) is None:
        raise HTTPException(status_code=404, detail=history.NOT_FOUND)
    messages = chats.messages(session_id)
    index = next((i for i, m in enumerate(messages) if m["message_id"] == message_id), None)
    if index is None or messages[index]["role"] != "assistant":
        raise HTTPException(status_code=404, detail=history.NOT_FOUND)
    target = messages[index]
    if history.more_left(target) <= 0:
        raise HTTPException(status_code=409, detail="There are no more suggestions for this answer.")
    refs = [s for s in target["used_sources"] or [] if s.get("chunk_id") is not None]
    texts = storage().chunks.texts([s["chunk_id"] for s in refs])
    contexts = [texts[s["chunk_id"]] for s in refs if texts.get(s["chunk_id"])]
    if not contexts:
        raise HTTPException(status_code=409, detail="The passages of this answer are no longer available.")
    question = next((m["content"] for m in reversed(messages[:index]) if m["role"] == "user"), "")
    try:
        new = generate(question, target["content"], contexts, shown_in_chat(messages), MORE_COUNT, is_urdu(target["content"]))
    except Exception as exc:
        _log(f"[chat] WARNING: more suggestions could not be written: {exc}")
        raise HTTPException(status_code=502, detail="Could not write new suggestions. Please try again.") from exc
    rounds = int(target.get("more_rounds") or 0) + 1
    if not new:
        rounds = settings.more_suggestions_max_rounds            # nothing new came back: the button goes away
    chats.add_more_followups(session_id, message_id, new, rounds)
    return {"questions": new, "more_left": max(0, settings.more_suggestions_max_rounds - rounds)}
