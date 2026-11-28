"""Speech-to-text with faster-whisper (local model, no network)."""
from __future__ import annotations

import io
import logging
import re
import threading
import time
from pathlib import Path

from backend.core.config import settings

log = logging.getLogger("speech")

# Common safety terms, so Whisper spells them the way the documents do.
INITIAL_PROMPT = (
    "Industrial safety management. Terms: PPE, LOTO, lockout tagout, permit to work, PTW, "
    "H2S, LEL, confined space, hot work, near miss, risk assessment, HAZOP, SOP."
)
# Urdu: keeps the English safety words that people say inside Urdu sentences as English words.
URDU_PROMPT = (
    "یہ صنعتی حفاظت کے بارے میں گفتگو ہے۔ انگریزی الفاظ جیسے PPE, LOTO, lockout tagout, permit to work, PTW, "
    "H2S, LEL, confined space, hot work, near miss, risk assessment, HAZOP, SOP, chapter, title, permit "
    "انگریزی میں ہی لکھیں۔"
)
SAMPLE_RATE = 16000
DEVANAGARI = re.compile("[ऀ-ॿ]")   # Hindi script: must never appear in the result


class SpeechUnavailable(Exception):
    """The feature is switched off or its model is missing / broken."""


class AudioProblem(Exception):
    """The uploaded audio cannot be used (unreadable or too long). Message is for the user."""


_model = None
_error: str | None = None
_load_lock = threading.Lock()        # only one thread loads the model
_run_lock = threading.Lock()         # only one transcription at a time (heavy on the CPU)


def model_dir() -> Path:
    return Path(settings.whisper_model_dir)


def compute_type() -> str:
    if settings.whisper_compute_type:
        return settings.whisper_compute_type
    return "float16" if settings.whisper_device == "cuda" else "int8"


def found() -> bool:
    return (model_dir() / "model.bin").is_file()


def available() -> bool:
    """Shown to the browser: switched on, model on disk, and it did not fail to load."""
    return settings.speech_enabled and found() and _error is None


def _load():
    global _model, _error
    if _model is not None:
        return _model
    with _load_lock:
        if _model is not None:
            return _model
        if not settings.speech_enabled:
            raise SpeechUnavailable("Speech is switched off on this server (SPEECH_ENABLED=false).")
        if not found():
            _error = f"Whisper model not found in {model_dir()} (WHISPER_MODEL_DIR)."
            log.error("[speech] %s Speech-to-text is disabled.", _error)
            raise SpeechUnavailable("Speech-to-text is not available: the model is missing on the server.")
        try:
            from faster_whisper import WhisperModel

            started = time.perf_counter()
            _model = WhisperModel(
                str(model_dir()),
                device=settings.whisper_device,
                compute_type=compute_type(),
                cpu_threads=settings.whisper_cpu_threads,
                local_files_only=True,    # never download anything
            )
            _error = None
            print(f"[speech] Whisper loaded in {time.perf_counter() - started:.1f} s "
                  f"({settings.whisper_device}, {compute_type()})", flush=True)
        except Exception as exc:
            _error = f"{type(exc).__name__}: {exc}"
            log.error("[speech] could not load Whisper: %s", _error)
            raise SpeechUnavailable("Speech-to-text is not available: the model could not be loaded.") from exc
        return _model


def status() -> dict:
    return {
        "enabled": settings.speech_enabled,
        "found": found(),
        "loaded": _model is not None,
        "model": model_dir().name,
        "model_dir": str(model_dir()),
        "device": settings.whisper_device,
        "compute_type": compute_type(),
        "cpu_threads": settings.whisper_cpu_threads,
        "language": settings.stt_language,
        "error": _error,
    }


def transcribe(data: bytes) -> dict:
    """Audio bytes (webm/opus, wav, mp3, m4a ...) -> text. Nothing is written to disk."""
    from faster_whisper import decode_audio

    try:
        audio = decode_audio(io.BytesIO(data), sampling_rate=SAMPLE_RATE)
    except Exception as exc:
        raise AudioProblem("The audio could not be read. Please record again.") from exc
    duration = len(audio) / SAMPLE_RATE
    if duration < 0.3:
        raise AudioProblem("The recording is too short.")
    if duration > settings.max_audio_seconds + 1:
        raise AudioProblem(f"The recording is longer than {settings.max_audio_seconds} seconds.")

    model = _load()
    with _run_lock:
        started = time.perf_counter()
        text, language, detected, passes = _transcribe_with_language_rule(model, audio)
        processing = time.perf_counter() - started
    return {
        "text": text,
        "language": language,              # the language of the result: "ur" or "en" (or the forced one)
        "detected_language": detected,     # what Whisper heard first
        "duration_seconds": round(duration, 2),
        "processing_seconds": round(processing, 2),
        "passes": passes,
    }


def _run(model, audio, language: str | None) -> tuple[str, str, float]:
    """One Whisper pass. language=None lets Whisper detect it. Returns (text, language, probability)."""
    segments, info = model.transcribe(
        audio,
        language=language,
        beam_size=5,
        vad_filter=True,
        initial_prompt=URDU_PROMPT if language == "ur" else INITIAL_PROMPT,
    )
    text = " ".join(segment.text.strip() for segment in segments).strip()
    return text, (language or info.language), float(getattr(info, "language_probability", 0.0) or 0.0)


def _transcribe_with_language_rule(model, audio) -> tuple[str, str, str, int]:
    """Language rule for Pakistan.

    STT_LANGUAGE=en or ur : that language only.
    STT_LANGUAGE=auto     : detect first.
        en              -> keep English
        hi or ur        -> transcribe again as Urdu (STT_HINDI_AS_URDU=true)
        anything else   -> transcribe again as English
    Safety net: if Hindi (Devanagari) letters are still in the text, transcribe once more as Urdu.
    Returns (text, final language, detected language, number of Whisper passes).
    """
    forced = settings.stt_language if settings.stt_language in ("en", "ur") else None
    if forced:
        text, language, _ = _run(model, audio, forced)
        passes, detected = 1, forced
    else:
        text, detected, probability = _run(model, audio, None)
        language, passes = detected, 1
        log.info("[speech] detected language %s (%.2f)", detected, probability)
        if detected == "en":
            pass
        elif detected in ("hi", "ur") and settings.stt_hindi_as_urdu:
            text, language, _ = _run(model, audio, "ur")
            passes += 1
        elif detected in ("hi", "ur"):
            pass                                   # Hindi kept as Hindi: switched off by STT_HINDI_AS_URDU=false
        else:
            text, language, _ = _run(model, audio, "en")
            passes += 1

    if settings.stt_hindi_as_urdu and language != "ur" and DEVANAGARI.search(text):
        text, language, _ = _run(model, audio, "ur")
        passes += 1
    if settings.stt_hindi_as_urdu and DEVANAGARI.search(text):
        log.warning("[speech] Devanagari letters are still in the transcript after the Urdu pass")
    return text, language, detected, passes
