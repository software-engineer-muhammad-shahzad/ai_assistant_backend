"""The connection to Ollama, and the two ways the chat model is called.

Every call goes through here, so three things are the same everywhere:
  * num_ctx   always CHAT_NUM_CTX. One window for all calls: Ollama reloads the model when num_ctx changes (about 11 s).
  * keep_alive  always OLLAMA_KEEP_ALIVE, so the models stay in memory between questions.
  * think     only sent to models that support it (MODEL_PROFILES), as true / false from CHAT_THINK.

The module only ever returns the ANSWER text (message.content). Models that think return the thinking in a separate
field; it is never shown, stored, logged or sent to the browser.
"""
from __future__ import annotations

from collections.abc import Iterator

import ollama

from backend.core.config import settings

# What each model family can do. The first entry whose prefix matches the CHAT_MODEL name (lower case) wins.
# A model that is not listed gets nothing extra: no `think` setting is sent to it.
#   think True   the model supports thinking: CHAT_THINK (true / false) is sent as `think`
#   think False  the model has no thinking: nothing is sent (Ollama would refuse the setting)
MODEL_PROFILES: tuple[tuple[str, dict], ...] = (
    ("qwen3", {"think": True}),          # qwen3, qwen3.5 (laptop 9b, server 122b) ...
    ("llama3", {"think": False}),        # llama3.2:3b, the emergency fallback
)

ollama_client = ollama.Client(host=settings.ollama_host, timeout=settings.ollama_timeout_seconds)
_short_clients: dict[float, ollama.Client] = {}      # clients with a shorter timeout, one per value


def _client(timeout: float | None = None) -> ollama.Client:
    """The normal client, or (for a short job such as rewriting a question) one with its own, shorter timeout."""
    if timeout is None:
        return ollama_client
    if timeout not in _short_clients:
        _short_clients[timeout] = ollama.Client(host=settings.ollama_host, timeout=timeout)
    return _short_clients[timeout]


def profile(model: str | None = None) -> dict:
    name = (model or settings.chat_model).lower()
    for prefix, found in MODEL_PROFILES:
        if name.startswith(prefix):
            return found
    return {}


def supports_think(model: str | None = None) -> bool:
    return bool(profile(model).get("think"))


def think_value(model: str | None = None):
    """What is sent as `think`: True / False from CHAT_THINK for a model that supports it, otherwise None (nothing sent)."""
    return bool(settings.chat_think) if supports_think(model) else None


def thinks(model: str | None = None) -> bool:
    """Will the model really think (so it needs room for its thinking)?"""
    return think_value(model) is True


def think_label() -> str:
    """The thinking setting for the logs: on / off, or "none" when nothing is sent."""
    value = think_value()
    return "none" if value is None else ("on" if value else "off")


def _think_args(no_think: bool = False) -> dict:
    value = think_value()
    if value is not None and no_think:
        value = False
    return {} if value is None else {"think": value}


def _options(options: dict | None) -> dict:
    """The caller's options with the one context window of the whole application."""
    return {**(options or {}), "num_ctx": settings.chat_num_ctx}


def chat_text(messages: list[dict], options: dict, timeout: float | None = None, no_think: bool = False) -> str:
    """One complete reply (no streaming). Returns only the answer text, never the thinking.

    timeout   give up after this many seconds instead of OLLAMA_TIMEOUT_SECONDS (short jobs)
    no_think  thinking off whatever CHAT_THINK says"""
    response = _client(timeout).chat(
        model=settings.chat_model, messages=messages, stream=False, options=_options(options),
        keep_alive=settings.ollama_keep_alive, **_think_args(no_think),
    )
    return response["message"]["content"] or ""


def chat_stream(messages: list[dict], options: dict, stats: dict | None = None) -> Iterator[str]:
    """The reply piece by piece. Yields only answer text (the thinking pieces are dropped here).

    If `stats` is given it is filled with prompt_tokens and answer_tokens (numbers only, from the last piece).

    Closing this generator closes the Ollama stream, so the model stops generating."""
    stream = None
    try:
        stream = ollama_client.chat(
            model=settings.chat_model, messages=messages, stream=True, options=_options(options),
            keep_alive=settings.ollama_keep_alive, **_think_args(),
        )
        for part in stream:
            if stats is not None:
                for key, name in (("prompt_tokens", "prompt_eval_count"), ("answer_tokens", "eval_count")):
                    if part.get(name) is not None:
                        stats[key] = part.get(name)
            text = part["message"]["content"]
            if text:
                yield text
    finally:
        close = getattr(stream, "close", None)
        if close:
            try:
                close()
            except Exception:
                pass


# ---------------------------------------------------------------------------------------------- installed models

def _full_name(name: str) -> str:
    """"bge-m3" and "bge-m3:latest" are the same model."""
    name = name.strip().lower()
    return name if ":" in name else name + ":latest"


def installed_models() -> set[str]:
    """The names of the models Ollama has (raises when Ollama cannot be reached)."""
    listing = ollama_client.list()
    items = listing["models"] if isinstance(listing, dict) else getattr(listing, "models", [])
    names = set()
    for item in items or []:
        name = item.get("model") or item.get("name") if isinstance(item, dict) else getattr(item, "model", None)
        if name:
            names.add(_full_name(name))
    return names


def missing_models() -> list[str]:
    """Clear messages for CHAT_MODEL / EMBED_MODEL that Ollama does not have. Empty list: both are there.
    Raises when Ollama cannot be reached."""
    have = installed_models()
    problems = []
    for setting_name, model in (("CHAT_MODEL", settings.chat_model), ("EMBED_MODEL", settings.embed_model)):
        if _full_name(model) not in have:
            problems.append(f"{setting_name} '{model}' is not installed in Ollama (install it with: ollama pull {model})")
    return problems
