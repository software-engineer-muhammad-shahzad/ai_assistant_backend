"""GET /api/health, /api/health/db and /api/health/ollama."""
from __future__ import annotations

from fastapi import APIRouter, Depends, HTTPException

from backend.core.config import settings
from backend.core import llm
from backend.core.llm import ollama_client
from backend.features.auth.deps import require_admin
from backend.features.search import rerank
from backend.features.users.models import User
from backend.storage import storage

router = APIRouter(tags=["health"])


@router.get("/health")
def health() -> dict[str, str]:
    """Open to everyone, so only a word: the reranker is listed only when it is switched on (RERANK_ENABLED)."""
    body = {"status": "ok"}
    reranker = rerank.status()
    if reranker is not None:
        body["reranker"] = reranker          # "ok", or "unavailable: why" (the search then uses the normal ranking)
    return body


@router.get("/health/db")
def health_db(_: User = Depends(require_admin)) -> dict:
    """ADMIN only. Checks the database connection (through the storage layer) and counts stored documents/chunks."""
    try:
        counts = storage().health.counts()
    except Exception as exc:
        raise HTTPException(status_code=503, detail=f"PostgreSQL error: {exc}")
    return {"backend": "postgres", "database": "connected", "documents": counts["documents"], "chunks": counts["chunks"]}


@router.get("/health/ollama")
def health_ollama(_: User = Depends(require_admin)) -> dict:
    """ADMIN only. Checks Ollama, that CHAT_MODEL and EMBED_MODEL are installed, and that the embedding size matches VECTOR(1024)."""
    try:
        result = ollama_client.embed(
            model=settings.embed_model,
            input="test sentence about PPE",
            keep_alive=settings.ollama_keep_alive,
        )
        vector = result["embeddings"][0]
    except Exception as exc:
        raise HTTPException(status_code=503, detail=f"Ollama error: {exc}")
    try:
        problems = llm.missing_models()
    except Exception as exc:
        problems = [f"could not list the models: {exc}"]
    return {
        "ollama": "connected" if not problems else "problem",
        "embed_model": settings.embed_model,
        "chat_model": settings.chat_model,
        "embedding_size": len(vector),
        "problems": problems,
    }
