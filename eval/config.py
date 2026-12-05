"""Where the evaluation keeps things. Every path and the database name come from backend/.env (defaults below), so the
same commands work on the air-gapped server."""
from __future__ import annotations

import os
from pathlib import Path

from backend.core.config import BACKEND_DIR, settings   # also loads backend/.env

EVAL_DATABASE = (os.getenv("EVAL_PG_DATABASE") or "safety_eval").strip()
CORPUS_DIR = Path(os.getenv("EVAL_CORPUS_DIR") or r"D:\safety_eval\corpus")
RESULTS_DIR = Path(os.getenv("EVAL_RESULTS_DIR") or r"D:\safety_eval\results")
BASELINE_DIR = Path(os.getenv("EVAL_BASELINE_DIR") or r"D:\safety_eval\baselines")
DEFAULT_SET = BACKEND_DIR / "eval" / "sets" / "dev.jsonl"
REAL_DATABASE = settings.pg_database       # the chatbot's own database, as read from backend/.env (never touched)
