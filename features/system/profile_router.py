"""GET /api/profile: what this instance is called and how it names things. No login (the login page needs it)."""
from __future__ import annotations

from fastapi import APIRouter

from backend.core.config import settings

router = APIRouter(tags=["profile"])


@router.get("/profile")
def get_profile() -> dict:
    """PUBLIC display data of the department profile, listed field by field. Names and texts come from profile.toml.
    The feature switches (only true or false) are the EFFECTIVE ones, so that the pages match what the application does
    when backend/.env overrides a switch. No other setting, no limit, path or value from backend/.env is returned."""
    profile = settings.profile
    return {
        "id": profile.id,
        "name": profile.name,
        "description": profile.description,
        "sources": {
            "knowledge": profile.texts["source_knowledge"],
            "my_documents": profile.texts["source_my_documents"],
            "records": profile.texts["source_records"],
        },
        "texts": {"records_not_connected": profile.texts["records_not_connected"]},
        "features": {"records_enabled": bool(settings.records_enabled)},
    }
