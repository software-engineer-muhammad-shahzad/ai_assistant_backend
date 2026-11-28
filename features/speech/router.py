"""/api/speech - offline speech-to-text and text-to-speech."""
from __future__ import annotations

from fastapi import APIRouter, Depends, File, HTTPException, Request, Response, UploadFile
from pydantic import BaseModel, Field

from backend.core.config import settings
from backend.features.audit.service import audit
from backend.features.auth.deps import get_current_user, require_admin
from backend.features.speech import stt, tts
from backend.features.users.models import User

router = APIRouter(prefix="/speech", tags=["speech"])


def availability() -> dict:
    """What the browser needs to know (sent with GET /api/auth/me)."""
    return {
        "enabled": settings.speech_enabled,
        "stt": stt.available(),
        "tts": tts.available(),
        "max_audio_seconds": settings.max_audio_seconds,
    }


class TtsRequest(BaseModel):
    text: str = Field(min_length=1, max_length=50_000)


@router.post("/transcribe")
def transcribe(request: Request, audio: UploadFile = File(...), user: User = Depends(get_current_user)) -> dict:
    """Audio from the browser (webm/opus, wav, mp3, m4a) -> text. The audio is only kept in memory."""
    if not settings.speech_enabled:
        raise HTTPException(status_code=503, detail="Speech is switched off on this server.")
    limit = settings.max_audio_mb * 1024 * 1024
    data = audio.file.read(limit + 1)
    if len(data) > limit:
        raise HTTPException(status_code=413, detail=f"The audio is larger than {settings.max_audio_mb} MB.")
    if not data:
        raise HTTPException(status_code=422, detail="The audio is empty.")
    try:
        result = stt.transcribe(data)
    except stt.AudioProblem as exc:
        raise HTTPException(status_code=422, detail=str(exc))
    except stt.SpeechUnavailable as exc:
        raise HTTPException(status_code=503, detail=str(exc))
    except Exception as exc:
        audit(request, user, "SPEECH_TRANSCRIBE", "SPEECH", None, False, {"error": type(exc).__name__})
        raise HTTPException(status_code=500, detail="The transcription failed.")
    # only the length and the time are recorded, never the audio or the text
    audit(request, user, "SPEECH_TRANSCRIBE", "SPEECH", None, True,
          {"duration_seconds": result["duration_seconds"], "processing_seconds": result["processing_seconds"],
           "language": result["language"], "detected_language": result["detected_language"],
           "passes": result["passes"]})
    return result


@router.post("/tts")
def text_to_speech(body: TtsRequest, _: User = Depends(get_current_user)) -> Response:
    """Text -> WAV audio. Not stored and not logged."""
    try:
        wav = tts.synthesize(body.text)
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc))
    except stt.SpeechUnavailable as exc:
        raise HTTPException(status_code=503, detail=str(exc))
    except Exception:
        raise HTTPException(status_code=500, detail="Could not create the audio.")
    return Response(content=wav, media_type="audio/wav", headers={"Cache-Control": "no-store"})


@router.get("/status")
def speech_status(_: User = Depends(require_admin)) -> dict:
    """ADMIN only: are the models found and loaded?"""
    return {"enabled": settings.speech_enabled, "stt": stt.status(), "tts": tts.status()}
