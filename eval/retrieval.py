"""Retrieval evaluation: how well does the search find the right chunks? No chat model answers anything.

Run from D:\\ai_assitant (the application is imported as `backend.*`):

    python -m backend.eval.retrieval                         # evaluate backend/eval/sets/dev.jsonl on the corpus
    python -m backend.eval.retrieval --check-set             # only check that every expected phrase exists in the corpus
    python -m backend.eval.retrieval --save-baseline NAME    # also keep this run as baseline NAME
    python -m backend.eval.retrieval --compare NAME          # old (baseline) vs new, per metric and per question
    python -m backend.eval.retrieval --set PATH --corpus FOLDER --reingest

It uses the real search path (translate.prepare -> select_chunks: hybrid vector + keyword, RRF, MIN_SIMILARITY,
RELATIVE_GAP, PG_KEYWORD_MIN_RANK ...) on a SEPARATE database, never safety_ai. See docs/evaluation.md.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

from backend.eval import config, metrics

ROOT = config.BACKEND_DIR.parent
SETTING_NAMES = ("embed_model", "chat_model", "chat_think", "chat_num_ctx", "search_mode", "search_top_k", "min_similarity",
                 "relative_gap", "max_chunks", "pg_keyword_min_rank", "keyword_keep_top", "rrf_k", "chunk_size",
                 "chunk_overlap", "embed_batch_size", "ocr_langs", "rerank_enabled", "rerank_model_file", "rerank_candidates",
                 "rerank_top_k", "rerank_min_score", "rerank_max_per_doc", "rerank_max_tokens",
                 "second_chance_enabled", "trigram_enabled")


def apply_overrides(pairs: list[str]) -> None:
    """--config NAME=VALUE (for example rerank_enabled=true): change a setting for this run only, with the type it has."""
    for pair in pairs:
        name, sep, raw = pair.partition("=")
        name = name.strip().lower()
        if not hasattr(config.settings, name) or not sep:
            raise SystemExit(f"--config {pair}: use NAME=VALUE with a setting name such as rerank_enabled=true")
        old = getattr(config.settings, name)
        value = raw.strip().lower() in ("1", "true", "yes", "on") if isinstance(old, bool) else type(old)(raw.strip())
        setattr(config.settings, name, value)
        print(f"setting {name} = {value!r} (this run only)")


def load_set(path: Path) -> tuple[dict, list[dict]]:
    """(the header of the file, the questions). The header is an optional first line {"_meta": {"set_version": "..."}}."""
    rows = []
    for n, line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
        if line.strip() and not line.lstrip().startswith("#"):
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError as exc:
                raise SystemExit(f"{path}, line {n}: not valid JSON ({exc})")
    meta, rows = metrics.split_set(rows)
    problems = metrics.validate_set(rows)
    if problems:
        raise SystemExit("The question set has problems:\n  " + "\n  ".join(problems))
    return meta, rows


def git_state() -> dict:
    def git(*args: str) -> str:
        return subprocess.run(["git", "-C", str(ROOT), *args], capture_output=True, text=True, timeout=30).stdout.strip()
    try:
        return {"commit": git("rev-parse", "--short", "HEAD") or "unknown", "dirty": bool(git("status", "--porcelain"))}
    except Exception:
        return {"commit": "unknown", "dirty": None}


# ------------------------------------------------------------------------------------------------ the check of the set

def check_set(rows: list[dict], folder: Path) -> int:
    """Offline: extract and chunk the corpus (no database, no embeddings) and test every expected item."""
    from backend.eval import corpus
    from backend.features.documents.ingestion.chunker import chunk_pages
    from backend.features.documents.ingestion.extractors import extract

    chunks: dict[str, list[dict]] = {}
    for path in corpus.corpus_files(folder):
        chunks[path.name] = [{"file_name": path.name, "chunk_text": text, "page_number": page}
                             for page, text in chunk_pages(extract(path))]
    bad = 0
    for q in rows:
        for item in q["expected"]:
            found = [c for c in chunks.get(item["doc"], []) if metrics.matches_item(c, item)]
            state = f"{len(found)} chunk(s), page(s) {sorted({c['page_number'] for c in found})}" if found else "NOT FOUND"
            bad += 0 if found else 1
            print(f"{'ok ' if found else 'BAD'} {q['id']:>3} {item['doc']}  {state}")
    print("\nall expected items exist in the corpus" if not bad else f"\n{bad} expected item(s) match no chunk")
    return 1 if bad else 0


# ------------------------------------------------------------------------------------------------------ the run

def prepare_search(q: dict):
    """What the search receives: THE SAME CALL AS THE APP (features/chat/answer.py::stream_answer).
    A question with `history` is a follow-up: the chat model rewrites it into a complete question first (an Urdu / mixed
    one directly into English). A question without history is translated or left alone, exactly as before."""
    from backend.features.chat import condense
    return condense.prepare(q["question"], q.get("history") or [])


def run_question(q: dict) -> dict:
    from backend.features.chat import second_chance
    from backend.features.search.selection import select_chunks

    started = time.perf_counter()
    prepared = prepare_search(q)
    tr = prepared.translation
    selection = select_chunks(prepared.search_text, None, prepared.english_query, scope=None, relaxed=False)
    selection = second_chance.improve(selection, prepared.search_text, select_chunks)
    search_ms = round((time.perf_counter() - started) * 1000, 1)

    ranked = [r for r in selection.report if not r.get("extra")]      # the search ranking (the neighbour fetch is no search result)
    score = metrics.score_question(q, ranked, selection.chunks)
    top5 = []
    for rank, row in enumerate(ranked[:5], start=1):
        top5.append({
            "rank": rank, "doc": row["file_name"], "page": row["page_number"], "chunk_index": row["chunk_index"],
            "rrf": row["rrf_score"], "vector": row["vector_similarity"], "keyword": row["keyword_score"],
            "rerank": row.get("rerank_score"),
            "decision": row.get("decision"), "reason": row.get("reason"),
            "text": " ".join(row["chunk_text"].split())[:150], "hit": score["hits"][rank - 1]})
    return {
        "id": q["id"], "question": q["question"], "lang": q["lang"], "category": q.get("category"),
        "history": q.get("history"), "searched_as": prepared.search_text, "answerable": q["answerable"], "expected": q["expected"],
        "score": score, "search_ms": search_ms,
        "condense": {"used": prepared.condensed, "seconds": prepared.condense_seconds, "error": prepared.condense_error},
        "translation": {"language": tr.language, "english_query": tr.english_query, "seconds": tr.seconds, "error": tr.error},
        "answers_because": selection.answers_because, "best_vector": selection.best_vector, "top_keyword": selection.top_keyword,
        "reranked": selection.reranked, "best_rerank": selection.best_rerank, "rerank_ms": selection.timings.get("rerank"),
        "rerank_note": selection.rerank_note, "second_chance": selection.second_chance, "n_sent": len(selection.chunks),
        "selected": [{"doc": c["file_name"], "page": c["page_number"], "chunk_index": c["chunk_index"]} for c in selection.chunks],
        "top5": top5,
    }


# ----------------------------------------------------------------------------------------------------- output

def pct(v) -> str:
    return "  -  " if v is None else f"{v * 100:5.1f}%"


def ms(v) -> str:
    return "-" if v is None else f"{v:.0f} ms"


ROWS = (("hit@1", "hit@1", pct), ("hit@3", "hit@3", pct), ("hit@5", "hit@5", pct), ("recall@5", "recall@5", pct),
        ("mrr", "MRR", lambda v: "  -  " if v is None else f"{v:.3f}"), ("sent_hit", "hit among chunks sent", pct),
        ("not_found_accuracy", "not-found accuracy", pct), ("false_not_found", "false-not-found", pct),
        ("avg_search_ms", "avg search time", ms), ("max_search_ms", "max search time", ms))


def scorecard(summary: dict, columns: tuple = ("all", "en", "ur", "mixed"), width: int = 9) -> str:
    """One table: a column per language (or per category)."""
    cols = [k for k in columns if k in summary]
    lines = ["metric".ljust(24) + "".join(k.rjust(width) for k in cols)]
    lines.append("questions (answerable)".ljust(24) + "".join(f"{summary[k]['questions']}({summary[k]['answerable']})".rjust(width) for k in cols))
    for key, label, fmt in ROWS:
        lines.append(label.ljust(24) + "".join(fmt(summary[k][key]).strip().rjust(width) for k in cols))
    return "\n".join(lines)


def category_scorecards(by_category: dict) -> str:
    """The categories, in two tables so that the lines stay short enough for a terminal."""
    names = list(by_category)
    return "\n\n".join(scorecard(by_category, tuple(names[i:i + 3]), 21) for i in range(0, len(names), 3))


def compare_text(old: dict, new: dict, old_name: str) -> str:
    lines = [f"COMPARE  baseline '{old_name}' ({old['run']['timestamp']}, commit {old['run']['git']['commit']})  ->  this run", ""]
    lines.append("metric".ljust(24) + "old".rjust(10) + "new".rjust(10) + "change".rjust(10))
    for key, label, fmt in ROWS:
        a, b = old["metrics"]["all"][key], new["metrics"]["all"][key]
        if a is None or b is None:
            change = "-"
        elif key.endswith("_ms"):
            change = f"{b - a:+.0f} ms"
        elif key == "mrr":
            change = f"{b - a:+.3f}"
        else:
            change = f"{(b - a) * 100:+.1f} pt"
        lines.append(label.ljust(24) + fmt(a).strip().rjust(10) + fmt(b).strip().rjust(10) + change.rjust(10))
    old_cat, new_cat = old.get("metrics_by_category") or {}, new.get("metrics_by_category") or {}
    if old_cat and new_cat:
        lines += ["", "per category (old -> new):"]
        for name in new_cat:
            if name not in old_cat:
                continue
            parts = []
            for key, label, fmt in ROWS[:8]:
                a, b = old_cat[name][key], new_cat[name][key]
                if a is not None and b is not None and key in ("hit@1", "recall@5", "sent_hit", "not_found_accuracy", "false_not_found"):
                    parts.append(f"{label} {fmt(a).strip()}->{fmt(b).strip()}")
            lines.append(f"  {name:<20} " + "  ".join(parts))
    lines += ["", "per question:"]
    old_q = {q["id"]: q for q in old["questions"]}
    for q in new["questions"]:
        o = old_q.get(q["id"])
        verdict = metrics.compare_questions(o["score"], q["score"]) if o else "new question"
        was = f"rank {o['score']['first_hit_rank']}" if o and o["score"]["answerable"] else ("not found ok" if o and o["score"]["not_found_ok"] else "-")
        now = f"rank {q['score']['first_hit_rank']}" if q["score"]["answerable"] else ("not found ok" if q["score"]["not_found_ok"] else "-")
        if q["score"]["answerable"] and not q["score"]["first_hit_rank"]:
            now = "no hit"
        if o and o["score"]["answerable"] and not o["score"]["first_hit_rank"]:
            was = "no hit"
        sent = f"sent {o.get('n_sent', len(o.get('selected', [])))}->{q.get('n_sent', len(q['selected']))}" if o else ""
        r_old, r_new = (o["score"].get("recall5") if o else None), q["score"].get("recall5")
        recall = f"recall {r_old:.2f}->{r_new:.2f}" if r_old is not None and r_new is not None else ""
        lines.append(f"  {q['id']:>3}  {verdict:<9} ({was} -> {now}) {recall} {sent}  {q['question'][:50]}")
    return "\n".join(lines)


def report_md(run: dict, cmp_text: str | None) -> str:
    s, r = run["settings"], run["run"]
    out = [f"# Retrieval evaluation  {r['timestamp']}" + ("  (QUICK run: a subset of the set)" if r.get("quick") else ""), "",
           f"* question set: `{r['set']}` version **{r['set_version']}** (sha256 {r['set_sha256'][:12]}), {len(run['questions'])} questions",
           f"* git commit: {r['git']['commit']}{' (uncommitted changes present)' if r['git']['dirty'] else ''}",
           f"* evaluation database: {r['database']} (never the chatbot database)", "", "## Scorecard (per language)", "", "```", scorecard(run["metrics"]), "```", "",
           "## Scorecard (per category)", "", "```", category_scorecards(run["metrics_by_category"]), "```", ""]
    out += ["## Settings of this run", "", "| setting | value |", "|---|---|"] + [f"| {k} | {v} |" for k, v in s.items()]
    tr = [q for q in run["questions"] if q["translation"]["english_query"]]
    out += ["", f"Chat model used for Urdu/mixed query translation: **{s['chat_model']}** "
                f"({len(tr)} question(s) were translated; English questions use no model).", "",
            "## Corpus", "", f"fingerprint {run['corpus']['fingerprint'][:16]}; ingestion "
            + ("skipped (unchanged)" if run["corpus"]["skipped"] else f"done in {run['corpus']['seconds']} s"), "",
            "| file | sha256 |", "|---|---|"] + [f"| {n} | {h[:16]} |" for n, h in run["corpus"]["checksums"].items()]
    if cmp_text:
        out += ["", "## Comparison", "", "```", cmp_text, "```"]
    out += ["", "## Questions"]
    for q in run["questions"]:
        sc = q["score"]
        status = ("hit at rank %s" % sc["first_hit_rank"] if sc["first_hit_rank"] else "NO HIT in the candidates") if q["answerable"] else (
            "correctly nothing selected" if sc["not_found_ok"] else "WRONGLY selected chunks")
        out += ["", f"### {q['id']}. {q['question']}", ""]
        if q.get("history"):
            out += ["Earlier turns of this chat (the search question is rewritten from them):"] + [f"> {t['role']}: {t['content']}" for t in q["history"]] + [""]
        out += [f"category {q.get('category')}, lang {q['lang']}, answerable {q['answerable']}: **{status}**; {len(q['selected'])} chunk(s) would go to the model"
                f" ({q['answers_because'] or 'rejected: below the minimum'}); best vector {q['best_vector']}, top keyword {q['top_keyword']}"
                f"{', best rerank ' + str(q['best_rerank']) + ' (rerank ' + ms(q['rerank_ms']) + ')' if q.get('reranked') else ''}; search {ms(q['search_ms'])}"]
        if q.get("condense", {}).get("used"):
            out.append(f"\nSearch question (rewritten from the chat, {q['condense']['seconds']} s): `{q['searched_as']}`")
        elif q["translation"]["english_query"]:
            out.append(f"\nEnglish search query: `{q['translation']['english_query']}`")
        if q.get("condense", {}).get("error"):
            out.append(f"\nThe rewrite was NOT used ({q['condense']['error']}); the question was searched as typed.")
        if q["expected"]:
            out.append("\nExpected: " + "; ".join(f"{e['doc']} ({e['location']})" for e in q["expected"]))
        out += ["", "| # | doc | page | rerank | rrf | vector | keyword | decision | hit | text |", "|---|---|---|---|---|---|---|---|---|---|"]
        for c in q["top5"]:
            out.append(f"| {c['rank']} | {c['doc']} | {c['page']} | {c.get('rerank')} | {c['rrf']} | {c['vector']} | {c['keyword']} | {c['decision']} | "
                       f"{'yes' if c['hit'] else 'no'} | {c['text'].replace('|', '/')} |")
    return "\n".join(out) + "\n"


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m backend.eval.retrieval", description=__doc__.split("\n\n")[0])
    ap.add_argument("--set", type=Path, default=config.DEFAULT_SET, help="question set (default: backend/eval/sets/dev.jsonl)")
    ap.add_argument("--corpus", type=Path, default=config.CORPUS_DIR, help="folder with the documents (default: EVAL_CORPUS_DIR)")
    ap.add_argument("--reingest", action="store_true", help="ingest again even if nothing changed")
    ap.add_argument("--check-set", action="store_true", help="only check the expected phrases against the corpus (no database)")
    ap.add_argument("--quick", action="store_true", help="only the questions marked quick in the set (the routine check)")
    ap.add_argument("--save-baseline", metavar="NAME", help="keep this run as a baseline under EVAL_BASELINE_DIR")
    ap.add_argument("--compare", metavar="NAME", help="compare with a saved baseline")
    ap.add_argument("--config", action="append", default=[], metavar="NAME=VALUE",
                    help="change a setting for this run only (repeatable), e.g. --config rerank_enabled=true")
    args = ap.parse_args(argv)
    for stream in (sys.stdout, sys.stderr):       # Urdu questions on a Windows console
        stream.reconfigure(encoding="utf-8", errors="replace")

    apply_overrides(args.config)
    meta, rows = load_set(args.set)
    set_version = meta.get("set_version") or metrics.NO_VERSION
    if args.check_set:
        return check_set(rows, args.corpus)
    if args.quick:
        rows = metrics.quick_only(rows)
        if not rows:
            raise SystemExit("No question in this set is marked quick.")
    old = None
    if args.compare:
        path = config.BASELINE_DIR / f"{args.compare}.json"
        if not path.is_file():
            raise SystemExit(f"No baseline '{args.compare}' in {config.BASELINE_DIR}")
        old = json.loads(path.read_text(encoding="utf-8"))
        problem = metrics.not_comparable_runs(old, set_version, args.quick, [q["id"] for q in rows])
        if problem:
            raise SystemExit(f"Cannot compare with '{args.compare}'. {problem}")
    if args.save_baseline and (config.BASELINE_DIR / f"{args.save_baseline}.json").exists():
        raise SystemExit(f"Baseline '{args.save_baseline}' already exists; choose another name (baselines are never overwritten).")

    from backend.eval import corpus, db
    db.activate()                                  # from here on only the evaluation database can be reached
    if db.ensure_database():
        print(f"created the evaluation database '{config.EVAL_DATABASE}'")
    info = corpus.ingest(args.corpus, args.reingest)

    print(f"asking {len(rows)} questions ...")
    results = []
    for q in rows:
        r = run_question(q)
        results.append(r)
        sc = r["score"]
        what = (f"hit rank {sc['first_hit_rank']}" if sc["first_hit_rank"] else "NO HIT") if q["answerable"] else (
            "not found (correct)" if sc["not_found_ok"] else "chunks selected (wrong)")
        print(f"  {q['id']:>3}  {what:<22} {r['search_ms']:>7.0f} ms  {q['question'][:55]}")
        if r["condense"]["used"] or r["condense"]["error"]:
            print(f"        rewritten: {r['searched_as']}" if r["condense"]["used"] else f"        rewrite failed: {r['condense']['error']}")

    now = datetime.now(ZoneInfo(config.settings.display_timezone))
    run = {
        "run": {"timestamp": now.strftime("%Y-%m-%d %H:%M"), "git": git_state(), "set": str(args.set), "set_version": set_version, "quick": args.quick,
                "set_sha256": hashlib.sha256(args.set.read_bytes()).hexdigest(), "database": config.EVAL_DATABASE},
        "settings": {k: getattr(config.settings, k) for k in SETTING_NAMES},
        "corpus": {k: info[k] for k in ("skipped", "seconds", "fingerprint", "checksums")},
        "metrics": metrics.summarize_by_lang([r["score"] for r in results], {r["id"]: r["search_ms"] for r in results}),
        "metrics_by_category": metrics.summarize_by_category([r["score"] for r in results], {r["id"]: r["search_ms"] for r in results}),
        "questions": results,
    }
    cmp_text = compare_text(old, run, args.compare) if old else None
    folder = config.RESULTS_DIR / (now.strftime("%Y-%m-%d_%H%M") + "_retrieval" + ("_quick" if args.quick else ""))
    (folder / "details").mkdir(parents=True, exist_ok=True)
    (folder / "results.json").write_text(json.dumps(run, indent=2, ensure_ascii=False), encoding="utf-8")
    (folder / "report.md").write_text(report_md(run, cmp_text), encoding="utf-8")
    for r in results:
        (folder / "details" / f"{r['id']:>02}.json".replace(" ", "0")).write_text(json.dumps(r, indent=2, ensure_ascii=False), encoding="utf-8")
    if args.save_baseline:
        config.BASELINE_DIR.mkdir(parents=True, exist_ok=True)
        (config.BASELINE_DIR / f"{args.save_baseline}.json").write_text(json.dumps(run, indent=2, ensure_ascii=False), encoding="utf-8")
        print(f"baseline saved: {config.BASELINE_DIR / (args.save_baseline + '.json')}")

    print("\nper language\n" + scorecard(run["metrics"]))
    print("\nper category\n" + category_scorecards(run["metrics_by_category"]))
    if cmp_text:
        print("\n" + cmp_text)
    print(f"\nresults: {folder}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
