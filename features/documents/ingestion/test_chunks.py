"""Try extract -> chunk -> embed on one file.

Run from D:\\ai_assitant:
    python -m backend.features.documents.ingestion.test_chunks "C:\\full\\path\\to\\file.pdf"
"""
import sys
import time

from backend.core.config import settings
from backend.features.documents.ingestion.chunker import chunk_pages
from backend.core.embeddings import EXPECTED_DIMENSIONS, EmbeddingError, embed_texts
from backend.features.documents.ingestion.extractors import ExtractionError, extract

PREVIEW_CHARS = 200


def main() -> int:
    if len(sys.argv) != 2:
        print('Usage: python -m backend.features.documents.ingestion.test_chunks "full path of a file"')
        return 2

    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    path = sys.argv[1]
    started = time.perf_counter()

    try:
        t0 = time.perf_counter()
        pages = extract(path)
        t_extract = time.perf_counter() - t0

        t0 = time.perf_counter()
        chunks = chunk_pages(pages)
        t_chunk = time.perf_counter() - t0

        t0 = time.perf_counter()
        vectors = embed_texts([text for _, text in chunks])
        t_embed = time.perf_counter() - t0
    except (ExtractionError, FileNotFoundError, EmbeddingError, ValueError) as exc:
        print(f"ERROR: {exc}")
        return 1

    total = time.perf_counter() - started

    print(f"File:             {path}")
    print(f"Number of pages:  {len(pages)}")
    print(f"Number of chunks: {len(chunks)}  "
          f"(chunk size {settings.chunk_size}, overlap {settings.chunk_overlap})")
    print(f"Vectors created:  {len(vectors)}")

    print("\nFirst 2 chunks:")
    for page_number, text in chunks[:2]:
        print(f"  [page {page_number}] {text[:PREVIEW_CHARS]!r}")

    if vectors:
        length = len(vectors[0])
        status = "OK" if length == EXPECTED_DIMENSIONS else f"WRONG, expected {EXPECTED_DIMENSIONS}"
        print(f"\nVector length:    {length}  ({status})")
        print(f"Vector type:      array('{vectors[0].typecode}')  (32-bit float)")
    else:
        print("\nNo chunks were created, so there are no vectors.")

    print(f"\nTime taken:       {total:.2f} s total "
          f"(extract {t_extract:.2f} s, chunk {t_chunk:.2f} s, embed {t_embed:.2f} s)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
