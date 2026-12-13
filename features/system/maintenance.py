"""Daily background job (one thread, started with the server). This file only holds the schedule; each
feature owns its step (permissions, audit, documents, system/storage_usage).

Every 24 hours (first run shortly after start-up):
  1. writes PERMISSION_EXPIRED to the audit log for each temporary permission that
     ended (once per grant),
  2. removes expired users' documents (database rows and files),
  3. removes answer feedback older than FEEDBACK_KEEP_MONTHS,
  4. writes a STORAGE_WARNING audit event (once per day) when less than PG_DISK_WARN_FREE_PERCENT of the disk is free.
Each step is separate: one failing does not stop the others.

It NEVER deletes or archives chats or audit rows: those leave the database only when an administrator
archives, verifies and deletes a month (features/archives). The reminder for that is computed when an
administrator opens the application.
"""
from __future__ import annotations

import threading
import time

from backend.features.documents import user_files
from backend.features.feedback import service as feedback
from backend.features.permissions import service as permissions_service

INTERVAL_SECONDS = 24 * 3600
FIRST_RUN_DELAY_SECONDS = 20

_thread: threading.Thread | None = None
_lock = threading.Lock()


def check_storage() -> int:
    from backend.features.system import storage_usage
    return 1 if storage_usage.check_and_warn() else 0


def run_once() -> None:
    steps = (
        ("permission expiry", permissions_service.log_expired_grants),
        ("expired uploads", user_files.remove_expired_uploads),
        ("old feedback", feedback.purge_old),
        ("storage warning", check_storage),
    )
    for name, step in steps:
        try:
            count = step()
            if count:
                print(f"[maintenance] {name}: {count}", flush=True)
        except Exception as exc:
            print(f"[maintenance] {name} failed: {exc}", flush=True)


def _loop() -> None:
    time.sleep(FIRST_RUN_DELAY_SECONDS)
    while True:
        run_once()
        time.sleep(INTERVAL_SECONDS)


def start_maintenance() -> None:
    global _thread
    with _lock:
        if _thread is None or not _thread.is_alive():
            _thread = threading.Thread(target=_loop, name="maintenance", daemon=True)
            _thread.start()
