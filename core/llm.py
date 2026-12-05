"""The connection to Ollama, and the two ways the chat model is called.

gpt-oss models are "reasoning" models: they think first, then write the answer. Ollama returns the
thinking in a separate field. This module only ever returns the ANSWER text (message.content), so the
thinking can never be shown, stored, logged or sent to the browser.

The `think` setting depends on the model family (found from the CHAT_MODEL name):
  * gpt-oss      -> think = THINK_LEVEL (low / medium / high)
  * qwen3 / qwen3.5 -> think = QWEN_THINK (true / false only)
  * anything else (llama3.2:3b ...) -> no think setting is sent
so changing CHAT_MODEL back and forth always works.
"""
from __future__ import annotations

from collections.abc import Iterator

import ollama

from backend.core.config import settings

ollama_client = ollama.Client(host=settings.ollama_host, timeout=settings.ollama_timeout_seconds)
_short_clients: dict[float, ollama.Client] = {}      # clients with a shorter timeout, one per value


def _client(timeout: float | None = None) -> ollama.Client:
    """The normal client, or (for a short job such as rewriting a question) one with its own, shorter timeout."""
    if timeout is None:
        return ollama_client
    if timeout not in _short_clients:
        _short_clients[timeout] = ollama.Client(host=settings.ollama_host, timeout=timeout)
    return _short_clients[timeout]

_cannot_think: set[str] = set()      # models Ollama refused the think setting for (remembered)


def family(model: str | None = None) -> str:
    """"gpt-oss", "qwen" or "other", from the model name."""
    name = (model or settings.chat_model).lower()
    if name.startswith("gpt-oss"):
        return "gpt-oss"
    if name.startswith("qwen3"):          # qwen3, qwen3.5, qwen3-coder ...
        return "qwen"
    return "other"


def think_value(model: str | None = None):
    """What is sent as `think`: a level for gpt-oss, True/False for Qwen, None (nothing sent) for the rest."""
    name = (model or settings.chat_model).lower()
    if name in _cannot_think:
        return None
    kind = family(name)
    if kind == "gpt-oss":
        return settings.think_level
    if kind == "qwen":
        return bool(settings.qwen_think)
    return None


def thinks(model: str | None = None) -> bool:
    """Will the model really think (so it needs room for its thinking)?"""
    value = think_value(model)
    return value is not None and value is not False


def think_label() -> str:
    """The thinking setting for the logs: low/medium/high, on/off, or "none" when nothing is sent."""
    value = think_value()
    if value is None:
        return "none"
    if isinstance(value, bool):
        return "on" if value else "off"
    return value


def _think_args(use_think: bool, no_think: bool = False) -> dict:
    value = think_value() if use_think else None
    if value is not None and no_think:
        value = "low" if family() == "gpt-oss" else False        # a gpt-oss model cannot switch thinking off
    return {} if value is None else {"think": value}


def _refused_think(exc: Exception) -> bool:
    """Ollama answered that this model does not support thinking."""
    return isinstance(exc, ollama.ResponseError) and "think" in str(exc).lower()


def _remember_no_think() -> None:
    _cannot_think.add(settings.chat_model.lower())
    print(f"[llm] '{settings.chat_model}' does not support thinking: continuing without it.", flush=True)


def chat_text(messages: list[dict], options: dict, timeout: float | None = None, no_think: bool = False) -> str:
    """One complete reply (no streaming). Returns only the answer text, never the thinking.

    timeout   give up after this many seconds instead of OLLAMA_TIMEOUT_SECONDS (short jobs)
    no_think  thinking off whatever QWEN_THINK says (the lowest level for a gpt-oss model)"""
    use_think = think_value() is not None
    client = _client(timeout)
    try:
        response = client.chat(
            model=settings.chat_model, messages=messages, stream=False, options=options,
            **_think_args(use_think, no_think),
        )
    except ollama.ResponseError as exc:
        if not (use_think and _refused_think(exc)):
            raise
        _remember_no_think()
        response = client.chat(
            model=settings.chat_model, messages=messages, stream=False, options=options,
        )
    return response["message"]["content"] or ""


def chat_stream(messages: list[dict], options: dict, stats: dict | None = None) -> Iterator[str]:
    """The reply piece by piece. Yields only answer text (the thinking pieces are dropped here).

    If `stats` is given it is filled with prompt_tokens and answer_tokens (numbers only, from the last piece).

    Closing this generator closes the Ollama stream, so the model stops generating."""
    use_think = think_value() is not None
    while True:
        stream = None
        started = False
        try:
            stream = ollama_client.chat(
                model=settings.chat_model, messages=messages, stream=True, options=options,
                **_think_args(use_think),
            )
            for part in stream:
                if stats is not None:
                    for key, name in (("prompt_tokens", "prompt_eval_count"), ("answer_tokens", "eval_count")):
                        if part.get(name) is not None:
                            stats[key] = part.get(name)
                text = part["message"]["content"]
                if text:
                    started = True
                    yield text
            return
        except ollama.ResponseError as exc:
            if use_think and not started and _refused_think(exc):
                _remember_no_think()
                use_think = False
                continue                  # try again without the think setting
            raise
        finally:
            close = getattr(stream, "close", None)
            if close:
                try:
                    close()
                except Exception:
                    pass
