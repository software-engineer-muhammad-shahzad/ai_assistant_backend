"""Speech: the endpoints (models mocked), the Urdu / Hindi language rule, audio checks, text cleaning for the voice."""
from __future__ import annotations

import io
import math
import struct
import wave

import pytest

from backend.core.config import settings
from backend.features.speech import stt, tts

from fakes import FakeVoice, FakeWhisper

RESULT = {"text": "what is the title of chapter four", "language": "en", "detected_language": "en",
          "duration_seconds": 2.5, "processing_seconds": 1.1, "passes": 1}


def wav_bytes(seconds=1.0, rate=16000):
    buffer = io.BytesIO()
    with wave.open(buffer, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(rate)
        w.writeframes(b"".join(struct.pack("<h", int(3000 * math.sin(i / 20))) for i in range(int(seconds * rate))))
    return buffer.getvalue()


@pytest.fixture(autouse=True)
def clean_models(monkeypatch):
    """The speech models are never loaded: module state is reset for every test."""
    monkeypatch.setattr(stt, "_model", None)
    monkeypatch.setattr(stt, "_error", None)
    monkeypatch.setattr(tts, "_voice", None)
    monkeypatch.setattr(tts, "_error", None)


# ------------------------------------------------------------------ /api/speech/transcribe

def post_audio(client, data=b"fake-audio-bytes", name="question.webm"):
    return client.post("/api/speech/transcribe", files={"audio": (name, data, "audio/webm")})


def test_transcribe_returns_the_text_and_records_only_numbers(user_client, monkeypatch, audit_events):
    monkeypatch.setattr(stt, "transcribe", lambda data: dict(RESULT))
    r = post_audio(user_client)
    assert r.status_code == 200 and r.json() == RESULT
    details = audit_events("SPEECH_TRANSCRIBE")[0]["details"]
    assert details == {"duration_seconds": 2.5, "processing_seconds": 1.1, "language": "en", "detected_language": "en", "passes": 1}
    assert "title of chapter" not in str(audit_events())                               # the text is never recorded


def test_transcribe_needs_a_login(anon):
    assert post_audio(anon).status_code == 401


def test_transcribe_rejects_bad_uploads(user_client, monkeypatch):
    monkeypatch.setattr(stt, "transcribe", lambda data: dict(RESULT))
    assert post_audio(user_client, b"").status_code == 422
    monkeypatch.setattr(settings, "max_audio_mb", 1)
    assert post_audio(user_client, b"x" * (1024 * 1024 + 5)).status_code == 413
    assert user_client.post("/api/speech/transcribe").status_code == 422             # no file at all
    monkeypatch.setattr(settings, "speech_enabled", False)
    r = post_audio(user_client)
    assert r.status_code == 503 and "switched off" in r.json()["detail"]


@pytest.mark.parametrize("error,status,text", [
    (stt.AudioProblem("The recording is too short."), 422, "too short"),
    (stt.SpeechUnavailable("The model is missing."), 503, "missing"),
    (RuntimeError("secret internals"), 500, "The transcription failed.")])
def test_transcribe_errors_have_the_right_status(user_client, monkeypatch, audit_events, error, status, text):
    monkeypatch.setattr(stt, "transcribe", lambda data: (_ for _ in ()).throw(error))
    r = post_audio(user_client)
    assert r.status_code == status and text in r.json()["detail"] and "secret" not in r.json()["detail"]
    if status == 500:
        failed = audit_events("SPEECH_TRANSCRIBE")[0]
        assert failed["success"] is False and failed["details"] == {"error": "RuntimeError"}


# ------------------------------------------------------------------ /api/speech/tts and /status

def test_tts_returns_wav_audio(user_client, monkeypatch):
    spoken = []
    monkeypatch.setattr(tts, "synthesize", lambda text: spoken.append(text) or b"RIFF....WAVE")
    r = user_client.post("/api/speech/tts", json={"text": "Wear a helmet."})
    assert r.status_code == 200 and r.headers["content-type"] == "audio/wav" and r.headers["cache-control"] == "no-store"
    assert r.content == b"RIFF....WAVE" and spoken == ["Wear a helmet."]


@pytest.mark.parametrize("error,status", [(ValueError("There is nothing to read aloud."), 422),
                                          (stt.SpeechUnavailable("voice missing"), 503), (RuntimeError("x"), 500)])
def test_tts_errors(user_client, monkeypatch, error, status):
    monkeypatch.setattr(tts, "synthesize", lambda text: (_ for _ in ()).throw(error))
    assert user_client.post("/api/speech/tts", json={"text": "hello"}).status_code == status


def test_tts_input_and_login_rules(user_client, anon):
    assert user_client.post("/api/speech/tts", json={"text": ""}).status_code == 422
    assert user_client.post("/api/speech/tts", json={"text": "x" * 50_001}).status_code == 422
    assert anon.post("/api/speech/tts", json={"text": "hello"}).status_code == 401


def test_the_speech_status_is_for_administrators(admin_client, user_client):
    assert user_client.get("/api/speech/status").status_code == 403
    body = admin_client.get("/api/speech/status").json()
    assert set(body) == {"enabled", "stt", "tts"} and body["stt"]["loaded"] is False and body["tts"]["loaded"] is False
    assert {"found", "model", "device", "compute_type", "language", "error"} <= set(body["stt"])
    assert {"found", "voice", "max_chars", "error"} <= set(body["tts"])


def test_the_browser_is_told_what_speech_can_do(user_client, monkeypatch):
    monkeypatch.setattr(stt, "available", lambda: True)
    monkeypatch.setattr(tts, "available", lambda: False)
    speech = user_client.get("/api/auth/me").json()["speech"]
    assert speech == {"enabled": True, "stt": True, "tts": False, "max_audio_seconds": 60}


# ------------------------------------------------------------------ the language rule (Pakistan: Urdu, not Hindi)

URDU_TEXT = "چپٹر چار کا ٹائٹل کیا ہے"
HINDI_TEXT = "चैप्टर चार का टाइटल क्या है"


def rule(model, **settings_values):
    for name, value in settings_values.items():
        setattr(settings, name, value)
    return stt._transcribe_with_language_rule(model, b"audio")


def test_english_stays_english_in_one_pass():
    model = FakeWhisper({None: ("what is ppe", "en")})
    assert rule(model) == ("what is ppe", "en", "en", 1) and [c["language"] for c in model.calls] == [None]


@pytest.mark.parametrize("heard", ["hi", "ur"])
def test_urdu_heard_as_hindi_is_transcribed_again_as_urdu(heard):
    model = FakeWhisper({None: (HINDI_TEXT, heard), "ur": (URDU_TEXT, "ur")})
    text, language, detected, passes = rule(model)
    assert (text, language, detected, passes) == (URDU_TEXT, "ur", heard, 2)
    assert [c["language"] for c in model.calls] == [None, "ur"] and model.calls[1]["prompt"] == stt.URDU_PROMPT
    assert not stt.DEVANAGARI.search(text)                                       # Hindi letters never reach the user


def test_another_language_is_transcribed_again_as_english():
    model = FakeWhisper({None: ("c'est quoi", "fr"), "en": ("what is it", "en")})
    assert rule(model) == ("what is it", "en", "fr", 2)


def test_hindi_can_be_kept_when_the_setting_is_off(monkeypatch):
    monkeypatch.setattr(settings, "stt_hindi_as_urdu", False)
    model = FakeWhisper({None: (HINDI_TEXT, "hi")})
    assert rule(model) == (HINDI_TEXT, "hi", "hi", 1)


@pytest.mark.parametrize("forced", ["en", "ur"])
def test_a_forced_language_is_used_in_one_pass(monkeypatch, forced):
    monkeypatch.setattr(settings, "stt_language", forced)
    model = FakeWhisper({forced: ("some text", forced)})
    assert rule(model) == ("some text", forced, forced, 1) and [c["language"] for c in model.calls] == [forced]


def test_devanagari_letters_are_a_reason_for_one_more_urdu_pass():
    model = FakeWhisper({None: (HINDI_TEXT, "en"), "ur": (URDU_TEXT, "ur")})      # heard as English but written in Hindi letters
    text, language, detected, passes = rule(model)
    assert (text, language, passes) == (URDU_TEXT, "ur", 2) and detected == "en"


def test_if_hindi_letters_remain_the_result_is_still_returned(caplog):
    model = FakeWhisper({None: (HINDI_TEXT, "hi"), "ur": (HINDI_TEXT, "ur")})
    assert rule(model)[0] == HINDI_TEXT
    assert "Devanagari" in caplog.text


# ------------------------------------------------------------------ audio checks and the model

def test_transcribe_decodes_real_audio_and_reports_the_length(monkeypatch):
    model = FakeWhisper({None: ("hello world", "en")})
    monkeypatch.setattr(stt, "_load", lambda: model)
    result = stt.transcribe(wav_bytes(1.0))
    assert result["text"] == "hello world" and result["language"] == "en" and result["passes"] == 1
    assert result["duration_seconds"] == pytest.approx(1.0, abs=0.05) and result["processing_seconds"] >= 0


@pytest.mark.parametrize("data,message", [(b"not audio at all", "could not be read"), (wav_bytes(0.1), "too short")])
def test_unusable_audio_is_refused(monkeypatch, data, message):
    monkeypatch.setattr(stt, "_load", lambda: FakeWhisper({None: ("x", "en")}))
    with pytest.raises(stt.AudioProblem, match=message):
        stt.transcribe(data)


def test_audio_longer_than_the_limit_is_refused(monkeypatch):
    monkeypatch.setattr(settings, "max_audio_seconds", 1)
    monkeypatch.setattr(stt, "_load", lambda: FakeWhisper({None: ("x", "en")}))
    with pytest.raises(stt.AudioProblem, match="longer than 1 seconds"):
        stt.transcribe(wav_bytes(3.0))


def test_the_whisper_model_must_be_switched_on_and_present(monkeypatch, tmp_path):
    monkeypatch.setattr(settings, "speech_enabled", False)
    with pytest.raises(stt.SpeechUnavailable, match="switched off"):
        stt._load()
    monkeypatch.setattr(settings, "speech_enabled", True)
    monkeypatch.setattr(settings, "whisper_model_dir", str(tmp_path))
    assert stt.found() is False and stt.available() is False
    with pytest.raises(stt.SpeechUnavailable, match="model is missing"):
        stt._load()
    assert "not found" in stt.status()["error"] and stt.available() is False
    (tmp_path / "model.bin").write_bytes(b"x")
    monkeypatch.setattr(stt, "_error", None)
    assert stt.found() is True and stt.available() is True


@pytest.mark.parametrize("device,configured,expected", [("cpu", "", "int8"), ("cuda", "", "float16"), ("cpu", "float32", "float32")])
def test_compute_type(monkeypatch, device, configured, expected):
    monkeypatch.setattr(settings, "whisper_device", device)
    monkeypatch.setattr(settings, "whisper_compute_type", configured)
    assert stt.compute_type() == expected


# ------------------------------------------------------------------ text-to-speech

@pytest.mark.parametrize("raw,clean", [
    ("**Wear** a _helmet_.", "Wear a helmet ."),      # markup becomes a space; the voice does not mind
    ("# Heading\n\nSome text.", "Heading. Some text."),
    ("- first step\n- second step\n1. third step", "first step. second step. third step"),
    ("See [the manual](http://x.y/z) now.", "See the manual now."),
    ("Strap the pallets [1]. Mark the walkway [2, 3] and [1-3].", "Strap the pallets. Mark the walkway and."),
    ("Before ```code here``` after", "Before after"),
    ("A <b>bold</b> word", "A bold word"),
    ("Line one\nLine two", "Line one. Line two"),
])
def test_text_is_cleaned_for_the_voice(raw, clean):
    assert tts.clean_text(raw) == clean


def test_long_text_is_cut_at_the_end_of_a_sentence():
    text = "First sentence here. Second sentence here. Third sentence here."
    assert tts.limit_text(text, 45) == "First sentence here. Second sentence here."
    assert tts.limit_text(text, 1000) == text
    assert tts.limit_text("x" * 100, 30) == "x" * 30                                # no sentence end: cut anywhere


def test_synthesize_makes_wav_audio_from_clean_text(monkeypatch):
    voice = FakeVoice()
    monkeypatch.setattr(tts, "_load", lambda: voice)
    monkeypatch.setattr(settings, "tts_max_chars", 40)
    audio = tts.synthesize("**Wear a helmet** [1]. Then strap the pallets. And more words.")
    with wave.open(io.BytesIO(audio)) as w:
        assert w.getnchannels() == 1 and w.getframerate() == 22050 and w.getnframes() > 0
    assert voice.spoken == ["Wear a helmet . Then strap the pallets."]             # cleaned, then cut at a sentence end
    with pytest.raises(ValueError, match="nothing to read"):
        tts.synthesize("[1] ** ")


def test_the_voice_files_must_exist(monkeypatch, tmp_path):
    voice = tmp_path / "voice.onnx"
    monkeypatch.setattr(settings, "piper_voice_path", str(voice))
    assert tts.found() is False
    voice.write_bytes(b"x")
    assert tts.found() is False                                                      # the .onnx.json must be next to it
    (tmp_path / "voice.onnx.json").write_text("{}")
    assert tts.found() is True and tts.available() is True
    monkeypatch.setattr(settings, "piper_voice_path", str(tmp_path / "other.onnx"))
    with pytest.raises(stt.SpeechUnavailable, match="voice is missing"):
        tts._load()
    monkeypatch.setattr(settings, "speech_enabled", False)
    with pytest.raises(stt.SpeechUnavailable, match="switched off"):
        tts._load()
