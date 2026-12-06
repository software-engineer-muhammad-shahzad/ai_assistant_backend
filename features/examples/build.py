"""Build the example-question pool for the documents that are already uploaded (a one-time job, run it by hand).

    python -m backend.features.examples.build              documents that have no question yet
    python -m backend.features.examples.build --all        every READY knowledge document again (replaces its questions)
    python -m backend.features.examples.build --doc 7      one document

It works in the foreground, one document at a time, and prints what was kept and dropped (and why) for each document. It uses the
database of backend/.env."""
from __future__ import annotations

import argparse
import sys

from backend.features.examples import service
from backend.storage import storage


def run(doc_ids: list[int]) -> list[service.Result]:
    results = []
    for doc_id in doc_ids:
        result = service.generate_for_document(doc_id)
        results.append(result)
        print(f"\n{result.file_name or doc_id}: kept {len(result.kept)}, dropped {len(result.dropped)}" + (f"  [{result.error}]" if result.error else ""))
        for k in result.kept:
            print(f"   KEPT    {k['score']:.2f}  {k['question']}")
        for d in result.dropped:
            print(f"   DROPPED {'-' if d['score'] is None else format(d['score'], '.2f'):>4}  {d['question']}   ({d['reason']})")
    return results


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m backend.features.examples.build", description=__doc__.split("\n\n")[0])
    ap.add_argument("--all", action="store_true", help="every READY knowledge document, replacing its questions")
    ap.add_argument("--doc", type=int, action="append", default=[], help="only this document id (can be repeated)")
    args = ap.parse_args(argv)
    for stream in (sys.stdout, sys.stderr):
        stream.reconfigure(encoding="utf-8", errors="replace", line_buffering=True)
    if args.doc:
        ids = args.doc
    elif args.all:
        ids = list(dict.fromkeys(r["doc_id"] for r in storage().examples.pool() if r["doc_id"] is not None))
    else:
        ids = [d["doc_id"] for d in storage().examples.documents_without_questions()]
    if not ids:
        print("Nothing to do: every document already has questions (use --all to write them again).")
        return 0
    results = run(ids)
    print(f"\nTotal: kept {sum(len(r.kept) for r in results)}, dropped {sum(len(r.dropped) for r in results)} in {len(results)} document(s).")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
