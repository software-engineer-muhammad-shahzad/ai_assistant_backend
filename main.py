"""Single entry point of the backend: builds the app and mounts the routers of the features.

Run from D:\\ai_assitant with: uvicorn backend.main:app --reload --port 8000
"""

import asyncio
import sys
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import APIRouter, FastAPI
from fastapi.middleware.cors import CORSMiddleware

from backend.core.config import settings
from backend.features.archives.router import router as archives_router
from backend.features.audit.router import router as audit_router
from backend.features.auth.router import router as auth_router
from backend.features.chat.history_router import router as chat_history_router
from backend.features.chat.router import router as chat_router
from backend.features.departments.router import router as departments_router
from backend.features.documents.ingestion.extractors import extract
from backend.features.documents.ingestion.worker import requeue_unfinished, start_worker
from backend.features.documents.my_router import router as my_documents_router
from backend.features.documents.router import router as documents_router
from backend.features.permissions.router import router as permissions_router
from backend.features.search.router import router as search_router
from backend.features.speech.router import router as speech_router
from backend.features.system.health import router as health_router
from backend.features.system.profile_router import router as profile_router
from backend.features.system.maintenance import start_maintenance
from backend.features.system.storage_usage import router as storage_usage_router
from backend.features.users.router import router as users_router


def print_startup_extract() -> None:
    """Test helper: print the extracted text of STARTUP_EXTRACT_FILE in the terminal."""
    name = settings.startup_extract_file.strip()
    if not name:
        return
    path = Path(name)
    if not path.is_absolute():
        path = Path(__file__).resolve().parent / path

    def show(line: str = "") -> None:
        # Never crash on characters the Windows console cannot display.
        enc = sys.stdout.encoding or "utf-8"
        print(line.encode(enc, "replace").decode(enc), flush=True)

    try:
        pages = extract(path)
    except Exception as exc:  # the server must still start
        show(f"[startup extract] FAILED for {path}: {exc}")
        return

    show("=" * 70)
    show(f"[startup extract] {path.name}: {len(pages)} pages with text")
    show("=" * 70)
    for number, text in pages:
        show(f"\n--- Page {number} ---")
        show(text)
    show("\n" + "=" * 70)
    show("[startup extract] end of file")
    show("=" * 70)


@asynccontextmanager
async def lifespan(app: FastAPI):
    # Run in a thread so a slow file (OCR) does not block the server loop.
    await asyncio.to_thread(print_startup_extract)
    start_worker()  # one background worker that indexes uploaded files in order
    start_maintenance()  # daily: permission expiry log, audit retention, expired uploads
    try:
        await asyncio.to_thread(requeue_unfinished)
    except Exception as exc:  # database may be down; the server should still start
        print(f"[ingest] could not re-queue unfinished documents: {exc}", flush=True)
    yield


app = FastAPI(title="AI Assistant Backend", lifespan=lifespan)

app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.cors_origins,
    allow_credentials=True,  # the login cookie
    allow_methods=["*"],
    allow_headers=["*"],
)

# Every feature has its own router; this is the only place that lists them. They are mounted under /api.
api = APIRouter(prefix="/api")
for feature_router in (
    auth_router, users_router, departments_router, permissions_router, audit_router,
    storage_usage_router, documents_router, my_documents_router, search_router, chat_router, chat_history_router, archives_router,
    speech_router, health_router, profile_router,
):
    api.include_router(feature_router)

app.include_router(api)
