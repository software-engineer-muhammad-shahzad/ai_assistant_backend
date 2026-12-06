"""Step 3: save a file and its chunks (with embeddings) into the database (backend/storage/).

    result = ingest_file(r"C:\\docs\\policy.pdf")
    print(result.status)        # INDEXED, SKIPPED or FAILED

Uses the existing tables `documents` and `document_chunks` through storage().documents (nothing is
created here, and there is no SQL in this file).
"""
from __future__ import annotations

import hashlib
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

from backend.features.documents.ingestion.chunker import chunk_pages
from backend.core.embeddings import embed_texts
from backend.features.documents.ingestion.extractors import extract
from backend.storage import storage
from backend.storage.errors import StorageFull

SOURCE_TYPES = ("KNOWLEDGE", "USER_UPLOAD")


@dataclass
class IngestResult:
    file_name: str
    status: str             # "INDEXED", "SKIPPED" or "FAILED"
    chunks: int
    message: str
    doc_id: int | None = None      # the document (set when it was indexed)


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def mark_pending(
    path: str | Path,
    source_type: str = "KNOWLEDGE",
    owner_user: str | None = None,
    expires_at: datetime | None = None,
    origin: str = "UPLOADS",
) -> None:
    """Show a file as PENDING in the list while it waits in the queue.

    Does nothing if the same file is already READY with the same content
    (ingest_file will skip it). Otherwise the existing row is set to PENDING,
    or a new PENDING row is created. ingest_file replaces it later.
    """
    path = Path(path).resolve()
    storage().documents.mark_pending(
        str(path), path.name, path.suffix.lower().lstrip("."), file_sha256(path),
        source_type, owner_user, expires_at, origin,
    )


def ingest_file(
    path: str | Path,
    source_type: str = "KNOWLEDGE",
    owner_user: str | None = None,
    expires_at: datetime | None = None,
    force: bool = False,
) -> IngestResult:
    """Extract, chunk, embed and store one file.

    force=True re-processes the file even if it is unchanged and already READY.
    """
    path = Path(path)
    file_name = path.name
    doc_id: int | None = None

    try:
        if source_type not in SOURCE_TYPES:
            raise ValueError(f"source_type must be one of {SOURCE_TYPES}, got '{source_type}'.")
        if not path.is_file():
            raise FileNotFoundError(f"File not found: {path}")

        path = path.resolve()
        file_hash = file_sha256(path)

        # 2 + 3. Already stored? Otherwise remove the old version and register the document
        #        as PROCESSING (committed before the slow part starts).
        start = storage().documents.begin_ingest(
            str(path), path.name, path.suffix.lower().lstrip("."), file_hash,
            source_type, owner_user, expires_at, force,
        )
        if start.skipped:
            return IngestResult(file_name, "SKIPPED", 0,
                                "Same file already indexed (same hash, status READY).")
        doc_id = start.doc_id

        # 4. Extract, chunk, embed.
        pages = extract(path)
        chunks = chunk_pages(pages)
        if not chunks:
            raise ValueError("No text could be extracted from this file.")
        vectors = embed_texts([text for _, text in chunks])

        # 5 + 6. Save all chunks and mark the document READY in one commit.
        storage().documents.finish_ingest(doc_id, len(pages), chunks, vectors)

        return IngestResult(file_name, "INDEXED", len(chunks),
                            f"Indexed {len(pages)} pages into {len(chunks)} chunks.", doc_id)

    except Exception as exc:
        # 7. Keep the row, mark it FAILED and store why.
        if isinstance(exc, StorageFull):
            message = str(exc)      # the disk of the database is full: a message meant for the user
        else:
            message = f"{type(exc).__name__}: {exc}"
        if doc_id is not None:
            try:
                storage().documents.mark_failed(doc_id, message)
            except Exception as db_exc:
                message += f" (also could not save the FAILED status: {db_exc})"
        return IngestResult(file_name, "FAILED", 0, message)
