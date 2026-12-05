"""The chat model wrapper: thinking only for models that support it, one context window, keep-alive, installed models."""
from __future__ import annotations

import ollama
import pytest

from backend.core import llm
from backend.core.config import settings


class Recorder:
    """A chat() that records what it was called with and replies as told."""

    def __init__(self, reply=None, stream=None):
        self.calls, self.reply, self.stream = [], reply, stream

    def __call__(self, **kwargs):
        self.calls.append(kwargs)
        return self.stream if kwargs.get("stream") else self.reply


def install(monkeypatch, **kw):
    recorder = Recorder(**kw)
    monkeypatch.setattr(llm.ollama_client, "chat", recorder)
    return recorder


@pytest.mark.parametrize("model,supported", [
    ("qwen3.5:9b", True), ("qwen3.5:122b", True), ("qwen3:8b", True), ("Qwen3.5:9B", True),
    ("llama3.2:3b", False), ("bge-m3", False), ("some-unknown-model", False)])
def test_the_capability_table_decides_who_gets_a_think_setting(monkeypatch, model, supported):
    monkeypatch.setattr(settings, "chat_model", model)
    recorder = install(monkeypatch, reply={"message": {"content": "hi"}})
    llm.chat_text([], {})
    assert llm.supports_think() is supported
    assert ("think" in recorder.calls[0]) is supported                                # not supported: nothing is sent at all


def test_the_capability_table_is_documented_and_the_first_match_wins():
    assert all(isinstance(prefix, str) and "think" in found for prefix, found in llm.MODEL_PROFILES)
    assert llm.profile("qwen3.5:122b") == {"think": True} and llm.profile("llama3.2:3b") == {"think": False}
    assert llm.profile("gpt-oss:120b") == {}                                         # no gpt-oss code is left


@pytest.mark.parametrize("setting,label", [(True, "on"), (False, "off")])
def test_chat_think_is_sent_as_true_or_false(monkeypatch, setting, label):
    monkeypatch.setattr(settings, "chat_model", "qwen3.5:9b")
    monkeypatch.setattr(settings, "chat_think", setting)
    recorder = install(monkeypatch, reply={"message": {"content": "hi"}})
    llm.chat_text([], {})
    assert recorder.calls[0]["think"] is setting and llm.think_label() == label and llm.thinks() is setting


def test_no_think_switches_thinking_off_for_one_call(monkeypatch):
    monkeypatch.setattr(settings, "chat_model", "qwen3.5:9b")
    monkeypatch.setattr(settings, "chat_think", True)
    recorder = install(monkeypatch, reply={"message": {"content": "hi"}})
    llm.chat_text([], {}, no_think=True)
    assert recorder.calls[0]["think"] is False


def test_the_label_for_a_model_without_thinking(monkeypatch):
    monkeypatch.setattr(settings, "chat_model", "llama3.2:3b")
    assert llm.think_label() == "none" and llm.thinks() is False


def test_every_call_gets_the_one_context_window_and_keep_alive(monkeypatch):
    monkeypatch.setattr(settings, "chat_num_ctx", 6144)
    monkeypatch.setattr(settings, "ollama_keep_alive", "12h")
    recorder = install(monkeypatch, reply={"message": {"content": "x"}})
    llm.chat_text([], {"temperature": 0, "num_ctx": 1024})                           # a caller cannot choose another window
    install_stream = Recorder(stream=iter([{"message": {"content": "y"}}]))
    monkeypatch.setattr(llm.ollama_client, "chat", install_stream)
    assert list(llm.chat_stream([], {"temperature": 0.2})) == ["y"]
    for call in (recorder.calls[0], install_stream.calls[0]):
        assert call["options"]["num_ctx"] == 6144 and call["keep_alive"] == "12h"
    assert recorder.calls[0]["options"]["temperature"] == 0


def test_the_short_client_is_asked_with_keep_alive_too(monkeypatch):
    recorder = Recorder(reply={"message": {"content": "x"}})
    monkeypatch.setattr(llm, "_client", lambda timeout=None: type("C", (), {"chat": staticmethod(recorder)})())
    llm.chat_text([], {}, timeout=5)
    assert recorder.calls[0]["keep_alive"] == settings.ollama_keep_alive and recorder.calls[0]["options"]["num_ctx"] == settings.chat_num_ctx


def test_the_embedding_request_carries_keep_alive(monkeypatch):
    from backend.core import embeddings
    seen = {}

    def embed(**kwargs):
        seen.update(kwargs)
        return {"embeddings": [[0.0] * 1024]}

    monkeypatch.setattr(embeddings.ollama_client, "embed", embed)
    monkeypatch.setattr(settings, "ollama_keep_alive", "7h")
    embeddings._embed_batch(["a sentence"])
    assert seen["keep_alive"] == "7h" and seen["model"] == settings.embed_model


# ------------------------------------------------------------------------------------------ installed models

class Listing:
    def __init__(self, *names):
        self.models = [type("M", (), {"model": n})() for n in names]


def test_missing_models_are_named_clearly(monkeypatch):
    monkeypatch.setattr(settings, "chat_model", "qwen3.5:122b")
    monkeypatch.setattr(settings, "embed_model", "bge-m3")
    monkeypatch.setattr(llm.ollama_client, "list", lambda: Listing("bge-m3:latest", "qwen3.5:9b"))
    problems = llm.missing_models()
    assert len(problems) == 1 and "CHAT_MODEL 'qwen3.5:122b'" in problems[0] and "ollama pull qwen3.5:122b" in problems[0]


def test_a_name_without_a_tag_means_latest_and_nothing_is_missing_when_both_exist(monkeypatch):
    monkeypatch.setattr(settings, "chat_model", "qwen3.5:9b")
    monkeypatch.setattr(settings, "embed_model", "bge-m3")
    monkeypatch.setattr(llm.ollama_client, "list", lambda: Listing("bge-m3:latest", "qwen3.5:9b"))
    assert llm.missing_models() == []
    monkeypatch.setattr(llm.ollama_client, "list", lambda: {"models": [{"model": "bge-m3"}]})
    assert "CHAT_MODEL" in llm.missing_models()[0]                                  # also the dictionary form of the answer


def test_the_start_up_check_prints_the_missing_model_and_never_stops_the_server(monkeypatch, capsys):
    from backend import main
    monkeypatch.setattr(settings, "chat_model", "qwen3.5:122b")
    monkeypatch.setattr(llm, "missing_models", lambda: ["CHAT_MODEL 'qwen3.5:122b' is not installed in Ollama"])
    main.check_models()
    assert "WARNING: CHAT_MODEL 'qwen3.5:122b' is not installed" in capsys.readouterr().out

    def down():
        raise ConnectionError("refused")

    monkeypatch.setattr(llm, "missing_models", down)
    main.check_models()                                                              # Ollama down: a message, no crash
    assert "not reachable" in capsys.readouterr().out


def test_the_health_check_lists_the_problems(admin_client, monkeypatch):
    from backend.features.system import health
    monkeypatch.setattr(health.ollama_client, "embed", lambda **k: {"embeddings": [[0.0] * 1024]})
    monkeypatch.setattr(llm, "missing_models", lambda: ["CHAT_MODEL 'x' is not installed in Ollama"])
    body = admin_client.get("/api/health/ollama").json()
    assert body["ollama"] == "problem" and body["problems"] == ["CHAT_MODEL 'x' is not installed in Ollama"]
    monkeypatch.setattr(llm, "missing_models", lambda: [])
    body = admin_client.get("/api/health/ollama").json()
    assert body["ollama"] == "connected" and body["problems"] == [] and body["embedding_size"] == 1024


def test_only_the_answer_is_returned_never_the_thinking(monkeypatch):
    monkeypatch.setattr(settings, "chat_model", "qwen3.5:9b")
    install(monkeypatch, reply={"message": {"content": "the answer", "thinking": "SECRET"}})
    assert llm.chat_text([], {}) == "the answer"
    pieces = [{"message": {"content": "", "thinking": "SECRET one"}}, {"message": {"content": "Hel", "thinking": ""}},
              {"message": {"content": "lo", "thinking": None}}, {"message": {"content": ""}}]
    install(monkeypatch, stream=iter(pieces))
    assert list(llm.chat_stream([], {})) == ["Hel", "lo"]


def test_closing_the_stream_closes_the_ollama_stream(monkeypatch):
    class Stream:
        closed = False

        def __iter__(self):
            yield {"message": {"content": "a"}}
            yield {"message": {"content": "b"}}

        def close(self):
            Stream.closed = True
    install(monkeypatch, stream=Stream())
    generator = llm.chat_stream([], {})
    next(generator)
    generator.close()                                                                    # the Stop button
    assert Stream.closed is True


def test_other_ollama_errors_are_not_hidden(monkeypatch):
    monkeypatch.setattr(settings, "chat_model", "qwen3.5:9b")
    monkeypatch.setattr(llm.ollama_client, "chat", lambda **k: (_ for _ in ()).throw(ollama.ResponseError("model not found", 404)))
    with pytest.raises(ollama.ResponseError, match="not found"):
        llm.chat_text([], {})
    with pytest.raises(ollama.ResponseError, match="not found"):
        list(llm.chat_stream([], {}))


def test_the_stream_reports_the_token_counts_without_any_text(monkeypatch):
    monkeypatch.setattr(settings, "chat_model", "qwen3.5:9b")
    pieces = [{"message": {"content": "", "thinking": "SECRET"}}, {"message": {"content": "Hi"}},
              {"message": {"content": ""}, "done": True, "prompt_eval_count": 412, "eval_count": 9}]
    install(monkeypatch, stream=iter(pieces))
    stats = {}
    assert list(llm.chat_stream([], {}, stats)) == ["Hi"]
    assert stats == {"prompt_tokens": 412, "answer_tokens": 9}                         # numbers only
    install(monkeypatch, stream=iter(pieces))
    assert list(llm.chat_stream([], {})) == ["Hi"]                                     # the counts are optional


def test_the_default_timeout_is_900_seconds():
    import os, subprocess, sys
    root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    code = "from backend.core.config import settings; print(settings.ollama_timeout_seconds)"
    out = subprocess.run([sys.executable, "-c", code], cwd=root, capture_output=True, text=True,
                         env={**os.environ, "OLLAMA_TIMEOUT_SECONDS": ""}).stdout           # not set: the built-in default
    assert out.strip().splitlines()[-1] == "900.0"


def test_the_client_waits_as_long_as_the_setting_says():
    assert llm.ollama_client._client.timeout.read == settings.ollama_timeout_seconds
