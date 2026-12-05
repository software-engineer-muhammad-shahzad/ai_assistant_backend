"""Prompt texts that live in files (backend/prompts/*.txt) instead of in the code.

A prompt is loaded when its module is imported, i.e. when the server starts. A missing or empty file is a clear start-up
error, never a surprise in the middle of someone's question."""
from __future__ import annotations

from pathlib import Path

PROMPT_DIR = Path(__file__).resolve().parent.parent / "prompts"


def load(name: str, folder: Path | None = None) -> str:
    path = (folder or PROMPT_DIR) / name
    try:
        text = path.read_text(encoding="utf-8").strip()
    except OSError as exc:
        raise RuntimeError(f"The prompt file '{path}' is missing or cannot be read ({exc}). "
                           "Restore it from Git; the server cannot start without it.") from exc
    if not text:
        raise RuntimeError(f"The prompt file '{path}' is empty. Restore it from Git.")
    return text
