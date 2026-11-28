"""Cleaning up the users' own document files (USER_UPLOADS_DIR)."""
from __future__ import annotations

from pathlib import Path

from backend.core.config import settings
from backend.core.timeutil import utcnow
from backend.features.audit.service import audit
from backend.storage import storage


def remove_user_file(file_path: str) -> bool:
    """Delete a user's file if it is inside USER_UPLOADS_DIR and no other row uses it."""
    try:
        path = Path(file_path).resolve()
        if not path.is_relative_to(Path(settings.user_uploads_dir).resolve()) or not path.is_file():
            return False
        if storage().documents.file_path_in_use(str(path)):
            return False
        path.unlink()
        return True
    except OSError:
        return False  # still being processed; the document row is already gone


def remove_expired_uploads() -> int:
    """Daily job step: delete the users' documents that expired (database rows, chunks, vectors and the file on
    disk). My Uploads files expire after USER_UPLOAD_DAYS, chat attachments after CHAT_ATTACHMENT_DAYS. Each
    deletion is written to the audit log (DOC_DELETE, reason "expired")."""
    removed = storage().documents.delete_expired_uploads(utcnow())
    for doc in removed:
        remove_user_file(doc["file_path"])
        audit(None, None, "DOC_DELETE", "DOCUMENT", doc["doc_id"], True,
              {"file_name": doc["file_name"], "source_type": "USER_UPLOAD", "origin": doc["origin"],
               "reason": "expired", "owner": doc["owner_user"]}, actor_name="system")
    return len(removed)
