"""How many tokens a prompt needs, so that nothing is ever cut silently.

Ollama cuts the START of a prompt that is larger than num_ctx (the rules at the top of the system message disappear)
and says nothing. So every chat-model call estimates its prompt first and shortens it itself when it would not fit.

The estimate needs no tokenizer. It was calibrated against Ollama's real prompt_eval_count on 13 real documents
(English prose, spreadsheets with many numbers, Urdu): letters cost little, digits and symbols a lot, Arabic script
in between. It is deliberately a little high (SAFETY), so a prompt that "fits" really fits.
"""
from __future__ import annotations

import logging

from backend.core.config import settings

log = logging.getLogger("rag.budget")

LETTER = 0.24          # tokens per Latin letter
DIGIT = 1.0
SYMBOL = 1.6           # punctuation and other symbols
ARABIC = 0.56          # per Urdu / Arabic-script character
SAFETY = 1.12          # the estimate is raised by this factor
PER_MESSAGE = 10       # role markers around each message
PER_PROMPT = 6         # the chat template around the whole prompt


def _is_arabic(ch: str) -> bool:
    return "؀" <= ch <= "ۿ" or "ݐ" <= ch <= "ݿ" or "ﭐ" <= ch <= "﷿" or "ﹰ" <= ch <= "﻿"


def estimate_tokens(text: str) -> int:
    total = 0.0
    for ch in text or "":
        if ch.isspace():
            continue
        if _is_arabic(ch):
            total += ARABIC
        elif ch.isdigit():
            total += DIGIT
        elif ch.isalpha():
            total += LETTER
        else:
            total += SYMBOL
    return int(total * SAFETY) + 1


def estimate_messages(messages: list[dict]) -> int:
    return PER_PROMPT + sum(estimate_tokens(m.get("content", "")) + PER_MESSAGE for m in messages)


def window() -> int:
    """The context window of every chat-model call (CHAT_NUM_CTX)."""
    return settings.chat_num_ctx


ANSWER_TOKENS = 1024          # room kept free in the window for the reply ...
THINKING_TOKENS = 2048        # ... plus this much more when the model thinks first


def reserve_tokens() -> int:
    """Tokens of the window a prompt must leave free for the reply (never more than half the window)."""
    from backend.core import llm
    return min(window() // 2, ANSWER_TOKENS + (THINKING_TOKENS if llm.thinks() else 0))


def prompt_limit(output_tokens: int) -> int:
    """The most tokens a prompt may have when the model needs `output_tokens` for its reply (and its thinking)."""
    return max(256, window() - output_tokens)


def clip_text(text: str, max_tokens: int) -> str:
    """The text cut at the end (at a word) so that its estimate is at most max_tokens."""
    if estimate_tokens(text) <= max_tokens:
        return text
    low, high = 0, len(text)
    while low < high:                      # the longest start that still fits
        mid = (low + high + 1) // 2
        if estimate_tokens(text[:mid]) <= max_tokens:
            low = mid
        else:
            high = mid - 1
    cut = text[:low]
    space = cut.rfind(" ")
    return (cut[:space] if space > low * 0.8 else cut).rstrip()


def warn(what: str) -> None:
    """A prompt had to be shortened: always visible in the server terminal and the log."""
    log.warning("prompt shortened to fit CHAT_NUM_CTX=%s: %s", window(), what)
    print(f"[chat] WARNING: prompt shortened to fit CHAT_NUM_CTX={window()}: {what}", flush=True)
