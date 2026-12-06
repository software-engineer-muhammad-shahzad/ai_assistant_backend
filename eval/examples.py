"""Build the welcome-screen example questions for the evaluation corpus and show what was kept and dropped.

    python -m backend.eval.examples [--docs NAME ...] [--all]

Runs on the evaluation database (never the chatbot's own database): applies sql/postgres/09 and 10 (example questions) when needed, ingests the corpus (nothing is done when it is unchanged), then writes, checks and stores the questions of the chosen
knowledge documents (default: the three real documents, the handbook, the SOP and the induction training). With --all, every
document of the corpus."""
from __future__ import annotations

import argparse
import sys

from backend.eval import config

REAL_DOCUMENTS = ("safety_handbook.pdf", "SOP-CH-004_Transfer_of_Hazardous_Liquids.docx", "Safety_Induction_Training.pptx")


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m backend.eval.examples", description=__doc__.split("\n\n")[0])
    ap.add_argument("--docs", nargs="*", default=list(REAL_DOCUMENTS), help="file names (default: the three real documents)")
    ap.add_argument("--all", action="store_true", help="every READY knowledge document of the corpus")
    ap.add_argument("--corpus", default=str(config.CORPUS_DIR))
    args = ap.parse_args(argv)
    for stream in (sys.stdout, sys.stderr):
        stream.reconfigure(encoding="utf-8", errors="replace", line_buffering=True)
    config.settings.examples_enabled = True

    from pathlib import Path
    from backend.eval import corpus, db
    db.activate()
    db.ensure_database()
    with db._connect(config.settings.pg_user, config.settings.pg_password, config.EVAL_DATABASE) as conn:
        for script in ("09_example_questions.sql", "10_example_management.sql"):
            conn.execute((db.SQL_DIR / script).read_text(encoding="utf-8"))
    corpus.ingest(Path(args.corpus), False)
    from backend.features.examples import build
    from backend.features.search import rerank
    from backend.storage import storage
    rerank.warm_up()
    docs = storage().examples.pool()
    names = {d["file_name"]: d["doc_id"] for d in docs if d["doc_id"] is not None}
    if args.all:
        ids = list(dict.fromkeys(d["doc_id"] for d in docs if d["doc_id"] is not None))
    else:
        missing = [n for n in args.docs if n not in names]
        if missing:
            raise SystemExit(f"Not a READY knowledge document in the corpus: {', '.join(missing)}")
        ids = [names[n] for n in args.docs]
    build.run(ids)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
