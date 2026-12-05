"""Step 2b: turn text into embedding vectors with the local Ollama model (bge-m3).

Vectors are returned as array.array("f", ...) (32-bit floats) so they can be
stored later in a PostgreSQL vector(1024) column.
"""
from __future__ import annotations

from array import array

from backend.core.config import settings
from backend.core.llm import ollama_client

EXPECTED_DIMENSIONS = 1024  # bge-m3 -> VECTOR(1024, FLOAT32)


class EmbeddingError(Exception):
    """Ollama could not create the embeddings."""


def _embed_batch(batch: list[str]) -> list[array]:
    try:
        result = ollama_client.embed(model=settings.embed_model, input=batch, keep_alive=settings.ollama_keep_alive)
        vectors = result["embeddings"]
    except Exception as exc:
        raise EmbeddingError(
            f"Could not get embeddings from Ollama at {settings.ollama_host} "
            f"(model '{settings.embed_model}'). Check that Ollama is running and "
            f"the model is installed: ollama pull {settings.embed_model}. Details: {exc}"
        ) from exc

    if len(vectors) != len(batch):
        raise EmbeddingError(
            f"Ollama returned {len(vectors)} vectors for {len(batch)} texts."
        )
    return [array("f", vector) for vector in vectors]


def embed_texts(texts: list[str]) -> list[array]:
    """Embed many texts. They are sent in batches of EMBED_BATCH_SIZE.

    Returns one array("f") per text, in the same order.
    """
    batch_size = max(1, settings.embed_batch_size)
    vectors: list[array] = []
    for start in range(0, len(texts), batch_size):
        vectors.extend(_embed_batch(texts[start:start + batch_size]))
    return vectors


def embed_query(text: str) -> array:
    """Embed one text (for example the user's question)."""
    return embed_texts([text])[0]
