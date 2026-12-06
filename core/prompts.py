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


def sections(name: str, wanted: tuple[str, ...], folder: Path | None = None) -> dict[str, str]:
    """A prompt file with several parts, each starting with a line like `[system]`. Every wanted part must exist and be
    non-empty, or the server cannot start (same rule as load())."""
    text = load(name, folder)
    parts: dict[str, list[str]] = {}
    current = None
    for line in text.splitlines():
        stripped = line.strip()
        if stripped.startswith("[") and stripped.endswith("]") and " " not in stripped:
            current = stripped[1:-1]
            parts[current] = []
        elif current is not None:
            parts[current].append(line)
    result = {key: "\n".join(lines).strip() for key, lines in parts.items()}
    missing = [key for key in wanted if not result.get(key)]
    if missing:
        raise RuntimeError(f"The prompt file '{(folder or PROMPT_DIR) / name}' has no (or an empty) part named {missing}. "
                           "Restore it from Git; the server cannot start without it.")
    return result
