"""The chat model wrapper: the thinking level, thinking text that is never returned, models without thinking."""
from __future__ import annotations

import ollama
import pytest

from backend.core import llm
from backend.core.config import settings


@pytest.fixture(autouse=True)
def reset_think_memory(monkeypatch):
    monkeypatch.setattr(llm, "_cannot_think", set())


class Recorder:
    """A chat() that records what it was called with and replies as told."""

    def __init__(self, reply=None, stream=None, refuse_think=False):
        self.calls, self.reply, self.stream, self.refuse_think = [], reply, stream, refuse_think

    def __call__(self, **kwargs):
        self.calls.append(kwargs)
        if self.refuse_think and "think" in kwargs:
            raise ollama.ResponseError('"model" does not support thinking', 400)
        return self.stream if kwargs.get("stream") else self.reply


def install(monkeypatch, **kw):
    recorder = Recorder(**kw)
    monkeypatch.setattr(llm.ollama_client, "chat", recorder)
    return recorder


@pytest.mark.parametrize("model,family,sent", [
    ("gpt-oss:120b", "gpt-oss", "low"), ("GPT-OSS:120B", "gpt-oss", "low"),
    ("qwen3.5:9b", "qwen", False), ("qwen3:8b", "qwen", False), ("Qwen3.5:9B", "qwen", False),
    ("llama3.2:3b", "other", None), ("bge-m3", "other", None)])
def test_each_model_family_is_sent_its_own_think_value(monkeypatch, model, family, sent):
    monkeypatch.setattr(settings, "chat_model", model)
    recorder = install(monkeypatch, reply={"message": {"content": "hi"}})
    llm.chat_text([], {})
    assert llm.family() == family
    if sent is None:
        assert "think" not in recorder.calls[0]                                      # nothing is sent at all
    else:
        assert recorder.calls[0]["think"] == sent and type(recorder.calls[0]["think"]) is type(sent)


@pytest.mark.parametrize("setting,sent,label", [(True, True, "on"), (False, False, "off")])
def test_qwen_gets_true_or_false_from_qwen_think(monkeypatch, setting, sent, label):
    monkeypatch.setattr(settings, "chat_model", "qwen3.5:9b")
    monkeypatch.setattr(settings, "qwen_think", setting)
    monkeypatch.setattr(settings, "think_level", "high")                             # a level is never sent to Qwen
    recorder = install(monkeypatch, reply={"message": {"content": "hi"}})
    llm.chat_text([], {})
    assert recorder.calls[0]["think"] is sent and llm.think_label() == label and llm.thinks() is setting


def test_labels_for_the_logs(monkeypatch):
    monkeypatch.setattr(settings, "think_level", "high")
    for model, label in (("gpt-oss:120b", "high"), ("llama3.2:3b", "none")):
        monkeypatch.setattr(settings, "chat_model", model)
        assert llm.think_label() == label


@pytest.mark.parametrize("level", ["low", "medium", "high"])
def test_the_think_level_is_passed_through(monkeypatch, level):
    monkeypatch.setattr(settings, "chat_model", "gpt-oss:120b")
    monkeypatch.setattr(settings, "think_level", level)
    recorder = install(monkeypatch, reply={"message": {"content": "x"}})
    llm.chat_text([{"role": "user", "content": "q"}], {"temperature": 0})
    assert recorder.calls[0]["think"] == level and recorder.calls[0]["model"] == "gpt-oss:120b"


def test_only_the_answer_is_returned_never_the_thinking(monkeypatch):
    monkeypatch.setattr(settings, "chat_model", "gpt-oss:120b")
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


def test_a_model_that_refuses_thinking_is_retried_without_it_and_remembered(monkeypatch, capsys):
    monkeypatch.setattr(settings, "chat_model", "gpt-oss:120b")
    recorder = install(monkeypatch, reply={"message": {"content": "fine"}}, refuse_think=True)
    assert llm.chat_text([], {}) == "fine" and llm.chat_text([], {}) == "fine"
    assert ["think" in c for c in recorder.calls] == [True, False, False]                 # asked once, then remembered
    assert "does not support thinking" in capsys.readouterr().out and llm.thinks() is False


def test_the_stream_is_retried_without_thinking_too(monkeypatch):
    monkeypatch.setattr(settings, "chat_model", "gpt-oss:120b")
    recorder = Recorder(refuse_think=True, stream=iter([{"message": {"content": "ok"}}]))
    monkeypatch.setattr(llm.ollama_client, "chat", recorder)
    assert list(llm.chat_stream([], {})) == ["ok"]


def test_other_ollama_errors_are_not_hidden(monkeypatch):
    monkeypatch.setattr(settings, "chat_model", "gpt-oss:120b")
    monkeypatch.setattr(llm.ollama_client, "chat", lambda **k: (_ for _ in ()).throw(ollama.ResponseError("model not found", 404)))
    with pytest.raises(ollama.ResponseError, match="not found"):
        llm.chat_text([], {})
    with pytest.raises(ollama.ResponseError, match="not found"):
        list(llm.chat_stream([], {}))


def test_the_stream_reports_the_token_counts_without_any_text(monkeypatch):
    monkeypatch.setattr(settings, "chat_model", "gpt-oss:120b")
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
