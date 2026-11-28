"""Stand-ins for the slow / external parts: the chat model, the embedding model and the speech models."""
from __future__ import annotations

import math
import re
import zlib
from types import SimpleNamespace

DIM = 1024


def text_vector(text: str) -> list[float]:
    """A fake embedding: words hashed into 1024 buckets, length 1. Two texts that share words are close
    (cosine similarity = share of the words), texts without common words have similarity 0."""
    vector = [0.0] * DIM
    for token in re.findall(r"\w+", text.lower()):
        vector[zlib.crc32(token.encode("utf-8")) % DIM] += 1.0
    norm = math.sqrt(sum(x * x for x in vector))
    if norm == 0:
        vector[0], norm = 1.0, 1.0
    return [x / norm for x in vector]


class FakeEmbedder:
    """Replaces ollama_client.embed. `calls` lists every batch of texts that was embedded."""

    def __init__(self) -> None:
        self.calls: list[list[str]] = []

    def embed(self, model=None, input=None, **kwargs):
        texts = [input] if isinstance(input, str) else list(input)
        self.calls.append(texts)
        return {"embeddings": [text_vector(t) for t in texts]}

    @property
    def embedded(self) -> list[str]:
        return [t for batch in self.calls for t in batch]


class FakeLLM:
    """Replaces ollama_client.chat. Queue the replies a test expects with `say(...)`.

    A reply is a string, a dict {"content": ..., "thinking": ...}, a callable(messages) -> str / dict, or an
    Exception (raised). A call without a queued reply is an error: no test talks to a real model by accident.
    `calls` records model, messages, stream, options and think of every call."""

    def __init__(self) -> None:
        self.replies: list = []
        self.calls: list[dict] = []

    def say(self, *replies) -> "FakeLLM":
        self.replies.extend(replies)
        return self

    def chat(self, model=None, messages=None, stream=False, options=None, think=None, **kwargs):
        self.calls.append({"model": model, "messages": messages, "stream": stream, "options": options,
                           "think": think, "kwargs": kwargs})
        if not self.replies:
            raise AssertionError("The chat model was called but the test queued no reply (fake_llm.say(...)).")
        reply = self.replies.pop(0)
        if callable(reply):
            reply = reply(messages)
        if isinstance(reply, Exception):
            raise reply
        content, thinking = (reply["content"], reply.get("thinking", "")) if isinstance(reply, dict) else (reply, "")
        counts = {k: reply[k] for k in ("prompt_eval_count", "eval_count") if isinstance(reply, dict) and k in reply}
        if not stream:
            return {"message": {"content": content, "thinking": thinking}}

        def pieces():
            if thinking:
                yield {"message": {"content": "", "thinking": thinking}}
            # a few characters at a time, like a real stream (a tag can be split between two pieces)
            for i in range(0, len(content), 7):
                yield {"message": {"content": content[i:i + 7], "thinking": ""}}
            if counts:                                       # Ollama puts the counts in the last piece
                yield {"message": {"content": ""}, "done": True, **counts}
        return pieces()

    @property
    def last_prompt(self) -> str:
        """All the text of the last call's messages."""
        return "\n".join(m["content"] for m in self.calls[-1]["messages"])


# ------------------------------------------------------------------ speech stand-ins

def segment(text: str):
    return SimpleNamespace(text=text)


class FakeWhisper:
    """A stand-in for the Whisper model. `script` maps the requested language (None = detect) to
    (text, detected_language)."""

    def __init__(self, script: dict, probability: float = 0.9) -> None:
        self.script = script
        self.probability = probability
        self.calls: list[dict] = []

    def transcribe(self, audio, language=None, **kwargs):
        self.calls.append({"language": language, "prompt": kwargs.get("initial_prompt")})
        text, spoken = self.script[language]
        info = SimpleNamespace(language=spoken, language_probability=self.probability)
        return iter([segment(text)]), info


class FakeVoice:
    """A stand-in for the Piper voice: writes 0.1 s of silence."""

    def __init__(self) -> None:
        self.spoken: list[str] = []

    def synthesize_wav(self, text, wav):
        self.spoken.append(text)
        wav.setnchannels(1)
        wav.setsampwidth(2)
        wav.setframerate(22050)
        wav.writeframes(b"\x00\x00" * 2205)
