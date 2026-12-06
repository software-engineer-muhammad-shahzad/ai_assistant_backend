"""Background worker: indexes files ONE AT A TIME.

Embedding is heavy on the CPU, so uploads are put in a queue and a single
thread processes them in order.
"""

from __future__ import annotations

import queue
import threading
from pathlib import Path

from backend.core.config import settings
from backend.features.documents.ingestion.pipeline import ingest_file
from backend.features.examples import service as examples
from backend.storage import storage

_jobs: queue.Queue = queue.Queue()
_thread: threading.Thread | None = None
_start_lock = threading.Lock()


def staging_dir() -> Path:
    """Temporary folder where uploaded files wait while they are indexed."""
    folder = Path(settings.upload_staging_dir).resolve()
    folder.mkdir(parents=True, exist_ok=True)
    return folder


def _remove_staged_copy(path: str | Path) -> None:
    """Delete an uploaded file after it is indexed (only inside the staging folder)."""
    try:
        file = Path(path).resolve()
        if file.is_relative_to(staging_dir()) and file.is_file():
            file.unlink()
    except OSError as exc:  # e.g. still open; harmless, the file is just left behind
        print(f"[ingest] could not remove {path}: {exc}", flush=True)


def _run() -> None:
    while True:
        path, source_type, owner_user, force, expires_at = _jobs.get()
        try:
            print(f"[ingest] started: {Path(path).name}", flush=True)
            result = ingest_file(
                path, source_type=source_type, owner_user=owner_user,
                expires_at=expires_at, force=force,
            )
            print(
                f"[ingest] {result.file_name}: {result.status} - {result.message}",
                flush=True,
            )
            if result.status == "INDEXED" and result.doc_id is not None and source_type == "KNOWLEDGE":
                try:
                    examples.schedule(result.doc_id)     # the example questions are written in the background, after indexing
                except Exception as exc:
                    print(f"[examples] could not queue {result.file_name}: {exc}", flush=True)
        except Exception as exc:  # the worker must never die
            print(f"[ingest] unexpected error for {path}: {exc}", flush=True)
        finally:
            # Uploaded files are never kept: the database holds the text and
            # vectors. (A FAILED upload must be uploaded again.)
            _remove_staged_copy(path)
            _jobs.task_done()


def start_worker() -> None:
    """Start the single worker thread (safe to call more than once)."""
    global _thread
    with _start_lock:
        if _thread is None or not _thread.is_alive():
            _thread = threading.Thread(target=_run, name="ingest-worker", daemon=True)
            _thread.start()


def enqueue(
    path: str | Path,
    force: bool = False,
    source_type: str = "KNOWLEDGE",
    owner_user: str | None = None,
    expires_at=None,
) -> None:
    _jobs.put((str(path), source_type, owner_user, force, expires_at))


def requeue_unfinished() -> None:
    """After a restart, pick up documents (knowledge and users' own) that never finished."""
    rows = storage().documents.unfinished()
    for row in rows:
        if Path(row["file_path"]).is_file():
            enqueue(row["file_path"], source_type=row["source_type"], owner_user=row["owner_user"],
                    expires_at=row["expires_at"])
        else:
            storage().documents.mark_failed(
                row["doc_id"], "The file is missing from disk, please upload it again.")
    if rows:
        print(f"[ingest] re-queued {len(rows)} unfinished document(s)", flush=True)
