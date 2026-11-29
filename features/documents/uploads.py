"""Saving an uploaded file safely (shared by the knowledge base and the users' own documents)."""
from __future__ import annotations

import os
import re
import uuid
from pathlib import Path

from fastapi import UploadFile

from backend.core.config import settings

ALLOWED_EXTENSIONS = (
    "pdf", "docx", "pptx", "xlsx", "csv", "txt", "jpg", "jpeg", "png", "tif", "tiff",
)
_WINDOWS_RESERVED = {"CON", "PRN", "AUX", "NUL",
                     *(f"COM{i}" for i in range(1, 10)),
                     *(f"LPT{i}" for i in range(1, 10))}
COPY_BLOCK = 1024 * 1024


def clean_filename(name: str) -> str:
    """Keep only the file name and replace unsafe characters."""
    name = name.replace("\\", "/").split("/")[-1].strip()
    stem, dot, ext = name.rpartition(".")
    if not dot:
        stem, ext = name, ""
    stem = re.sub(r"[^\w\-. ()]", "_", stem, flags=re.UNICODE).strip(" .")
    stem = re.sub(r"\s+", " ", stem)[:150] or "document"
    if stem.upper() in _WINDOWS_RESERVED:
        stem = f"_{stem}"
    ext = re.sub(r"[^A-Za-z0-9]", "", ext).lower()
    return f"{stem}.{ext}" if ext else stem


def save_upload(upload: UploadFile, dest_dir: Path, limit_bytes: int) -> tuple[Path | None, int, str | None]:
    """Save to a temp file, then move it into place. Returns (path, size, error)."""
    original = upload.filename or ""
    safe = clean_filename(original)
    ext = safe.rpartition(".")[2].lower() if "." in safe else ""
    if ext not in ALLOWED_EXTENSIONS:
        return None, 0, (
            f"'{original}' is not a supported file type. "
            f"Allowed: {', '.join(ALLOWED_EXTENSIONS)}."
        )

    tmp = dest_dir / f".{uuid.uuid4().hex}.part"
    size = 0
    try:
        with tmp.open("wb") as out:
            while block := upload.file.read(COPY_BLOCK):
                size += len(block)
                if size > limit_bytes:
                    return None, size, (
                        f"'{original}' is larger than the {settings.max_upload_mb} MB limit."
                    )
                out.write(block)
        if size == 0:
            return None, 0, f"'{original}' is empty."

        dest = dest_dir / safe
        try:
            os.replace(tmp, dest)  # overwrites a file with the same name
        except PermissionError:
            return None, size, (
                f"'{safe}' is being processed right now. Please try again in a moment."
            )
        return dest, size, None
    finally:
        tmp.unlink(missing_ok=True)
