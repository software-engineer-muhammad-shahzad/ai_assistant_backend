"""Step 2a: split extracted pages into chunks, keeping the page number of each.

    pages = extract(path)              # [(1, "text"), (2, "text"), ...]
    chunks = chunk_pages(pages)        # [(1, "chunk"), (1, "chunk"), (2, "chunk"), ...]
"""
from __future__ import annotations

import re

from langchain_text_splitters import RecursiveCharacterTextSplitter

from backend.core.config import settings

Chunk = tuple[int, str]  # (page_number, chunk_text)

MIN_CHUNK_CHARS = 20  # shorter chunks are noise (page numbers, stray words)
URDU_FULL_STOP = "۔"

# Tried in this order: paragraph, line, Urdu full stop, English sentence end, word, character.
SEPARATORS = ["\n\n", "\n", URDU_FULL_STOP, ". ", " ", ""]


def clean_text(text: str) -> str:
    """Remove extra spaces and blank lines."""
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    text = text.replace(" ", " ")           # non-breaking space
    text = re.sub(r"[ \t\f\v]+", " ", text)      # runs of spaces/tabs -> one space
    text = re.sub(r" *\n *", "\n", text)         # spaces around line breaks
    text = re.sub(r"\n{3,}", "\n\n", text)       # many blank lines -> one
    return text.strip()


def _make_splitter() -> RecursiveCharacterTextSplitter:
    return RecursiveCharacterTextSplitter(
        chunk_size=settings.chunk_size,
        chunk_overlap=settings.chunk_overlap,
        separators=SEPARATORS,
        length_function=len,
    )


def chunk_pages(pages: list[tuple[int, str]]) -> list[Chunk]:
    """Split every page into chunks. Each chunk keeps the page it came from."""
    if settings.chunk_overlap >= settings.chunk_size:
        raise ValueError(
            f"CHUNK_OVERLAP ({settings.chunk_overlap}) must be smaller than "
            f"CHUNK_SIZE ({settings.chunk_size})."
        )
    splitter = _make_splitter()
    chunks: list[Chunk] = []
    for page_number, text in pages:
        cleaned = clean_text(text)
        if not cleaned:
            continue
        # Each page is split on its own so a chunk never mixes two pages.
        for piece in splitter.split_text(cleaned):
            piece = piece.strip()
            if len(piece) >= MIN_CHUNK_CHARS:
                chunks.append((page_number, piece))
    return chunks
