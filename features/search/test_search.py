"""Try the search from the terminal and compare the modes.

Run from D:\\ai_assitant:
    python -m backend.features.search.test_search "what are the source of noise?"
    python -m backend.features.search.test_search "what are the source of noise?" --mode vector
    python -m backend.features.search.test_search "what are the source of noise?" --mode keyword
    python -m backend.features.search.test_search "what are the source of noise?" --mode hybrid -k 3

--mode is vector, keyword or hybrid (default: SEARCH_MODE from backend/.env).
"""
import argparse
import sys
import time

from backend.core.config import SEARCH_MODES, settings
from backend.core.embeddings import EmbeddingError
from backend.features.search.search import build_text_query, search_by_mode

PREVIEW_CHARS = 250


def _num(value, fmt: str) -> str:
    return format(value, fmt) if value is not None else "-"


def main() -> int:
    parser = argparse.ArgumentParser(description="Search the knowledge base from the terminal.")
    parser.add_argument("question")
    parser.add_argument("top_k", nargs="?", type=int, default=5, help="number of results (default 5)")
    parser.add_argument("-k", dest="k", type=int, help="number of results (same as the number above)")
    parser.add_argument("--mode", choices=SEARCH_MODES, default=settings.search_mode)
    args = parser.parse_args()
    top_k = args.k or args.top_k

    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    timings: dict = {}
    started = time.perf_counter()
    try:
        # Fetch SEARCH_TOP_K from each search (like the chat does), then show the best top_k.
        results = search_by_mode(args.question, settings.search_top_k, args.mode, timings=timings)
    except (EmbeddingError, ValueError) as exc:
        print(f"ERROR: {exc}")
        return 1
    except Exception as exc:
        print(f"ERROR: search failed: {exc}")
        return 1
    total = (time.perf_counter() - started) * 1000

    print(f"Question: {args.question}")
    print(f"Mode:     {args.mode}")
    if args.mode != "vector":
        print(f"Keyword query: {build_text_query(args.question)}")
    stages = " | ".join(f"{k} {v:.1f}" for k, v in timings.items())
    print(f"Found {len(results)} candidate(s); showing {min(top_k, len(results))}"
          f"   (ms: {stages} | total {total:.1f})\n")
    if not results:
        print("No results. Is any document indexed and READY? "
              "For keyword search, has 03_text_index.sql been run?")
        return 0

    for number, r in enumerate(results[:top_k], start=1):
        text = " ".join(r["chunk_text"].split())
        print(
            f"{number}. vec {_num(r['vector_similarity'], '.3f')} (rank {_num(r['vector_rank'], 'd')})"
            f" | kw {_num(r['keyword_score'], '.1f')} (rank {_num(r['keyword_rank'], 'd')})"
            f" | rrf {_num(r['rrf_score'], '.5f')} | {r['file_name']} | page {r['page_number']}"
        )
        print(f"   {text[:PREVIEW_CHARS]}{'...' if len(text) > PREVIEW_CHARS else ''}\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
