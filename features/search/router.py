"""GET /api/search - administrators only: search the indexed knowledge base (no answer is generated)."""
from __future__ import annotations

from typing import Literal

from fastapi import APIRouter, Depends, HTTPException, Query

from backend.core.config import settings
from backend.features.auth.deps import require_admin
from backend.core.embeddings import EmbeddingError
from backend.features.search.search import search_by_mode
from backend.features.users.models import User

router = APIRouter(tags=["search"])


@router.get("/search")
def search(
    user: User = Depends(require_admin),
    q: str = Query(..., min_length=2, description="The question to search for"),
    k: int = Query(5, ge=1, le=20, description="How many results to return"),
    mode: Literal["vector", "keyword", "hybrid"] | None = Query(
        None, description="vector, keyword (full-text search) or hybrid. Default: SEARCH_MODE from .env"
    ),
) -> dict:
    """Search the indexed knowledge base (no answer is generated).

    Each result has vector_similarity, vector_rank, keyword_score, keyword_rank and
    rrf_score (a value is null when that search did not find the chunk).
    """
    question = q.strip()
    if len(question) < 2:
        raise HTTPException(status_code=422, detail="q must be at least 2 characters.")
    used_mode = mode or settings.search_mode
    timings: dict = {}
    try:
        results = search_by_mode(question, k, used_mode, user.username, timings=timings)[:k]
    except EmbeddingError as exc:
        raise HTTPException(status_code=503, detail=str(exc))
    except Exception as exc:
        raise HTTPException(status_code=503, detail=f"Search failed: {exc}")
    for result in results:
        result["similarity"] = result["vector_similarity"]  # kept for older clients
    return {
        "query": question,
        "mode": used_mode,
        "count": len(results),
        "timings_ms": timings,
        "results": results,
    }
