"""Single entry point of the backend: builds the app and mounts the routers of the features.

Run from D:\\ai_assitant with: uvicorn backend.main:app --reload --port 8000
"""

import asyncio
from contextlib import asynccontextmanager

from fastapi import APIRouter, FastAPI
from fastapi.middleware.cors import CORSMiddleware

from backend.core.config import settings
from backend.features.archives.router import router as archives_router
from backend.features.audit.router import router as audit_router
from backend.features.auth.router import router as auth_router
from backend.features.chat.history_router import router as chat_history_router
from backend.features.chat.router import router as chat_router
from backend.features.departments.router import router as departments_router
from backend.features.documents.ingestion.worker import requeue_unfinished, start_worker
from backend.features.documents.my_router import router as my_documents_router
from backend.features.documents.router import router as documents_router
from backend.features.permissions.router import router as permissions_router
from backend.features.search.router import router as search_router
from backend.features.speech.router import router as speech_router
from backend.features.system.health import router as health_router
from backend.features.system.maintenance import start_maintenance
from backend.features.system.storage_usage import router as storage_usage_router
from backend.features.users.router import router as users_router


@asynccontextmanager
async def lifespan(app: FastAPI):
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
    speech_router, health_router,
):
    api.include_router(feature_router)

app.include_router(api)
