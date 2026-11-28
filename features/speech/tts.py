"""Text-to-speech with Piper (local voice, no network)."""
from __future__ import annotations

import io
import logging
import re
import threading
import time
import wave
from pathlib import Path

from backend.core.config import settings
from backend.features.speech.stt import SpeechUnavailable

log = logging.getLogger("speech")

_voice = None
_error: str | None = None
_load_lock = threading.Lock()
_run_lock = threading.Lock()         # one synthesis at a time


def voice_path() -> Path:
    return Path(settings.piper_voice_path)


def found() -> bool:
    p = voice_path()
    return p.is_file() and Path(str(p) + ".json").is_file()


def available() -> bool:
    return settings.speech_enabled and found() and _error is None


def _load():
    global _voice, _error
    if _voice is not None:
        return _voice
    with _load_lock:
        if _voice is not None:
            return _voice
        if not settings.speech_enabled:
            raise SpeechUnavailable("Speech is switched off on this server (SPEECH_ENABLED=false).")
        if not found():
            _error = f"Piper voice not found: {voice_path()} (PIPER_VOICE_PATH; the .onnx.json must be next to it)."
            log.error("[speech] %s Text-to-speech is disabled.", _error)
            raise SpeechUnavailable("Text-to-speech is not available: the voice is missing on the server.")
        try:
            from piper import PiperVoice

            started = time.perf_counter()
            _voice = PiperVoice.load(str(voice_path()))
            _error = None
            print(f"[speech] Piper voice loaded in {time.perf_counter() - started:.1f} s", flush=True)
        except Exception as exc:
            _error = f"{type(exc).__name__}: {exc}"
            log.error("[speech] could not load the Piper voice: %s", _error)
            raise SpeechUnavailable("Text-to-speech is not available: the voice could not be loaded.") from exc
        return _voice


def status() -> dict:
    return {
        "enabled": settings.speech_enabled,
        "found": found(),
        "loaded": _voice is not None,
        "voice": voice_path().name,
        "voice_path": str(voice_path()),
        "max_chars": settings.tts_max_chars,
        "error": _error,
    }


# ------------------------------------------------------------------ text cleaning

_CODE_BLOCK = re.compile(r"```.*?```", re.S)
_LINK = re.compile(r"!?\[([^\]]*)\]\([^)]*\)")           # [text](url) -> text
_SOURCE_MARK = re.compile(r"\s*\[\s*\d+(?:\s*[,;-]\s*\d+)*\s*\]")   # [1]  [2, 3]  [1-3]
_HTML = re.compile(r"<[^>]+>")
_LIST_BULLET = re.compile(r"^\s*(?:[-*+]|\d+[.)])\s+", re.M)
_HEADING = re.compile(r"^\s{0,3}#{1,6}\s*", re.M)
_MARKUP_CHARS = re.compile(r"[*_`~#>|]+")


def clean_text(text: str) -> str:
    """Plain sentences for the voice: no markdown symbols, no [1] markers."""
    text = _CODE_BLOCK.sub(" ", text)
    text = _LINK.sub(r"\1", text)
    text = _SOURCE_MARK.sub("", text)
    text = _HTML.sub(" ", text)
    text = _HEADING.sub("", text)
    text = _LIST_BULLET.sub("", text)
    text = _MARKUP_CHARS.sub(" ", text)
    # a line break ends a sentence: add a full stop so the voice pauses
    text = re.sub(r"([^\s.!?:;,])[ \t]*\n+[ \t]*", r"\1. ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text


def limit_text(text: str, max_chars: int) -> str:
    """Cut to max_chars, at the end of a sentence when possible."""
    if len(text) <= max_chars:
        return text
    cut = text[:max_chars]
    end = max(cut.rfind(". "), cut.rfind("! "), cut.rfind("? "))
    return cut[: end + 1] if end > max_chars * 0.5 else cut


def synthesize(text: str) -> bytes:
    """Text -> WAV bytes (in memory only)."""
    text = limit_text(clean_text(text), settings.tts_max_chars)
    if not text:
        raise ValueError("There is nothing to read aloud.")
    voice = _load()
    buffer = io.BytesIO()
    with _run_lock:
        with wave.open(buffer, "wb") as wav:
            voice.synthesize_wav(text, wav)
    return buffer.getvalue()
