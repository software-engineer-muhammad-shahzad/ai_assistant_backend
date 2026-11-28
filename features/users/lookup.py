"""Finding the user a route is about (shared by the users and permissions routes)."""
from __future__ import annotations

from fastapi import HTTPException

from backend.core.http import db_call
from backend.features.users import service as user_service
from backend.features.users.models import User


def target_user(user_id: int) -> User:
    """The user with this id, or a 404."""
    user = db_call(user_service.get_by_id, user_id)
    if user is None:
        raise HTTPException(status_code=404, detail="User not found.")
    return user
