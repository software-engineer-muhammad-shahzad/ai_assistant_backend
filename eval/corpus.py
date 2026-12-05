"""The corpus: its checksums, and ingesting it into the evaluation database with the real ingestion pipeline."""
from __future__ import annotations

import hashlib
import json
import time
from pathlib import Path

from backend.eval import config, db

INGESTION_CODE = ("features/documents/ingestion/chunker.py", "features/documents/ingestion/extractors.py",
                  "features/documents/ingestion/pipeline.py", "core/embeddings.py")


def corpus_files(folder: Path) -> list[Path]:
    from backend.features.documents.ingestion.extractors import SUPPORTED_EXTENSIONS
    return sorted(p for p in folder.iterdir() if p.is_file() and p.suffix.lower() in SUPPORTED_EXTENSIONS)


def checksums(files: list[Path]) -> dict[str, str]:
    from backend.features.documents.ingestion.pipeline import file_sha256
    return {p.name: file_sha256(p) for p in files}


def ingestion_settings() -> dict:
    s = config.settings
    return {"embed_model": s.embed_model, "chunk_size": s.chunk_size, "chunk_overlap": s.chunk_overlap,
            "embed_batch_size": s.embed_batch_size, "ocr_langs": s.ocr_langs}


def code_fingerprint() -> str:
    digest = hashlib.sha256()
    for rel in INGESTION_CODE:
        digest.update((config.BACKEND_DIR / rel).read_bytes())
    return digest.hexdigest()[:16]


def fingerprint(sums: dict[str, str]) -> str:
    """One value for 'the files, the ingestion settings and the ingestion code are the same as last time'."""
    payload = json.dumps({"files": sums, "settings": ingestion_settings(), "code": code_fingerprint()}, sort_keys=True)
    return hashlib.sha256(payload.encode()).hexdigest()


def ingest(folder: Path, reingest: bool, say=print) -> dict:
    """Make the evaluation database hold exactly this corpus. Skips the work when nothing changed.

    Returns {"skipped": bool, "seconds": float, "documents": [{file, status, chunks, message}]}.
    """
    from backend.features.documents.ingestion.pipeline import ingest_file

    files = corpus_files(folder)
    if not files:
        raise db.EvalDatabaseError(f"The corpus folder {folder} has no documents.")
    sums = checksums(files)
    wanted = fingerprint(sums)
    if (not reingest and db.get_meta("corpus_fingerprint") == wanted and db.ready_documents() == len(files)):
        say(f"corpus unchanged ({len(files)} files, same settings): ingestion skipped")
        return {"skipped": True, "seconds": 0.0, "documents": [], "fingerprint": wanted, "checksums": sums}
    say(f"ingesting {len(files)} files into '{config.EVAL_DATABASE}' ...")
    started = time.perf_counter()
    db.reset_schema()
    results = []
    for path in files:
        r = ingest_file(path, "KNOWLEDGE")
        say(f"  {r.status:8} {path.name}  ({r.chunks} chunks)" + ("" if r.status == "INDEXED" else f"  {r.message}"))
        results.append({"file": path.name, "status": r.status, "chunks": r.chunks, "message": r.message})
    failed = [r for r in results if r["status"] != "INDEXED"]
    if failed:
        raise db.EvalDatabaseError("Ingestion failed for: " + ", ".join(r["file"] for r in failed))
    db.set_meta("corpus_fingerprint", wanted)
    return {"skipped": False, "seconds": round(time.perf_counter() - started, 1), "documents": results,
            "fingerprint": wanted, "checksums": sums}
