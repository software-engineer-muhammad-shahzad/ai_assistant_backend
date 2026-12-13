"""Answer-quality evaluation: what does the APP answer? No fixes here, only measuring.

Run from D:\\ai_assitant:

    python -m backend.eval.answers --save-baseline NAME [--config rerank_enabled=true ...] [--only 17,19,20] [--compare NAME]

Every question goes through the same path as the chat (features/chat/answer.py::stream_answer: follow-up rewrite, search,
reranker and not-found cut-off, prompt budget, the chat model) on the SEPARATE evaluation database. The answers are judged by
eval/answer_checks.py (required facts, "not found" wording, sources, language). The full answers are saved with the results.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

from backend.eval import answer_checks as ac, config, metrics
from backend.eval.retrieval import SETTING_NAMES, apply_overrides, git_state, load_set

ANSWER_SETTINGS = SETTING_NAMES + ("answer_language", "answer_temperature", "answer_seed", "followup_suggestions", "condense_enabled", "rerank_device")


# ------------------------------------------------------------------------------------------------- one question

def ask(q: dict) -> dict:
    """Run one question through stream_answer and collect the answer, the sources and the times."""
    from backend.core import llm
    from backend.features.chat import answer, condense, second_chance

    rec: dict = {"usage": {}}
    originals = (condense.prepare, answer.select_chunks, llm.chat_stream)

    def prepare(*args, **kwargs):
        t = time.perf_counter()
        try:
            return originals[0](*args, **kwargs)
        finally:
            rec["prepare_s"] = round(time.perf_counter() - t, 2)

    def select(*args, **kwargs):
        t = time.perf_counter()
        try:
            rec["selection"] = originals[1](*args, **kwargs)
            return rec["selection"]
        finally:
            rec["search_s"] = round(time.perf_counter() - t, 2)

    def chat_stream(messages, options, stats=None):
        rec["calls"] = rec.get("calls", 0) + 1                  # a second call = the language safety net regenerated the answer
        stats = rec["usage"] if stats is None else stats       # the app's own dict is filled; it is kept for the report
        rec["usage"] = stats
        return originals[2](messages, options, stats)

    improve = second_chance.improve

    def second(*args, **kwargs):
        result = improve(*args, **kwargs)
        rec["selection"], rec["second_chance"] = result, result.second_chance   # the result the answer is written from
        return result

    condense.prepare, answer.select_chunks, llm.chat_stream = prepare, select, chat_stream
    second_chance.improve = second
    started = time.perf_counter()
    text, final, sources, error, searched_as, queries = [], None, [], None, None, []
    number_check = None
    t_sources = t_first = None
    try:
        for event in answer.stream_answer(q["question"], q.get("history") or [], owner_user=None):
            now = time.perf_counter() - started
            kind = event["type"]
            if kind == "sources":
                sources, t_sources = event["sources"], now
            elif kind == "token":
                t_first = t_first if t_first is not None else now
                text.append(event["text"])
            elif kind == "final_answer":
                final = event["text"]
            elif kind == "number_check":
                number_check = event["record"]
            elif kind == "search_used":
                searched_as = event["text"]
            elif kind == "query":
                queries.append(event["english"])
            elif kind == "error":
                error = event["message"]
    finally:
        condense.prepare, answer.select_chunks, llm.chat_stream = originals
        second_chance.improve = improve
    total = time.perf_counter() - started
    selection = rec.get("selection")
    reply = (final if final is not None else "".join(text)).strip()
    return {
        "answer": reply, "error": error, "sources": [{"file_name": s.get("file_name"), "page": s.get("page")} for s in sources],
        "searched_as": searched_as or (queries[0] if queries else None),
        "best_rerank": selection.best_rerank if selection else None, "reranked": bool(selection and selection.reranked),
        "n_sent": len(selection.chunks) if selection else 0,
        "second_chance": rec.get("second_chance"),
        "usage": rec["usage"], "model_calls": rec.get("calls", 0),
        "regenerated": rec.get("calls", 0) - (1 if number_check else 0) > 1,        # for the language
        "number_check": number_check,
        "times": {"prepare_s": rec.get("prepare_s"), "search_s": rec.get("search_s"),
                  "rerank_s": round(selection.timings["rerank"] / 1000, 2) if selection and "rerank" in selection.timings else None,
                  "to_sources_s": round(t_sources, 2) if t_sources is not None else None,
                  "first_token_s": round(t_first, 2) if t_first is not None else None,
                  "generation_s": round(total - t_sources, 2) if t_sources is not None and text else None,
                  "total_s": round(total, 2)},
    }


def run_question(q: dict) -> dict:
    got = ask(q)
    checks = ac.check_answer(q, got["answer"], got["sources"], config.settings.answer_language)
    return {"id": q["id"], "question": q["question"], "lang": q["lang"], "category": q.get("category"), "history": q.get("history"),
            "answerable": q["answerable"], "expected_docs": [e["doc"] for e in q["expected"]],
            "answer_facts": q.get("answer_facts"), "forbidden": q.get("forbidden"), "must_not_contain": q.get("must_not_contain"), **got, "checks": checks}


# ---------------------------------------------------------------------------------------------------- numbers

def _share(n: int, d: int) -> float | None:
    return None if not d else n / d


def summarize(results: list[dict]) -> dict:
    ans = [r for r in results if r["answerable"]]
    un = [r for r in results if not r["answerable"]]
    langs = [r["checks"]["language"]["ok"] for r in results if r["checks"]["language"]["ok"] is not None]
    levels = [r["checks"]["unanswerable"]["level"] for r in un]
    times = [r["times"]["total_s"] for r in results]
    return {
        "questions": len(results), "answerable": len(ans), "unanswerable": len(un),
        "correct": _share(sum(r["checks"]["facts"]["verdict"] == "correct" for r in ans), len(ans)),
        "partial": _share(sum(r["checks"]["facts"]["verdict"] == "partial" for r in ans), len(ans)),
        "wrong": _share(sum(r["checks"]["facts"]["verdict"] == "wrong" for r in ans), len(ans)),
        "false_refusal": _share(sum(r["checks"]["false_refusal"] for r in ans), len(ans)),
        "cited": _share(sum(r["checks"]["citations"]["cited_ok"] for r in ans), len(ans)),
        "language_ok": _share(sum(langs), len(langs)),
        "regenerated": _share(sum(bool(r.get("regenerated")) for r in results), sum(1 for r in results if r.get("model_calls"))),
        "pass": _share(levels.count("PASS"), len(un)), "pass_context": _share(levels.count("PASS_CONTEXT"), len(un)),
        "fail": _share(levels.count("FAIL"), len(un)),
        "not_found_accuracy": _share(levels.count("PASS") + levels.count("PASS_CONTEXT"), len(un)),
        "avg_total_s": round(sum(times) / len(times), 1) if times else None,
        "max_total_s": round(max(times), 1) if times else None,
    }


def summarize_groups(results: list[dict], key) -> dict:
    groups: dict = {}
    for r in results:
        groups.setdefault(key(r), []).append(r)
    return {name: summarize(rows) for name, rows in groups.items()}


METRIC_ROWS = (("correct", "correct answers"), ("partial", "partial"), ("wrong", "wrong"), ("false_refusal", "false refusals"),
               ("cited", "sources include expected doc"), ("language_ok", "language ok"),
               ("regenerated", "language safety net used"),
               ("pass", "unanswerable: PASS"), ("pass_context", "unanswerable: PASS_CONTEXT"), ("fail", "unanswerable: FAIL"),
               ("not_found_accuracy", "not-found accuracy (PASS+CONTEXT)"), ("avg_total_s", "avg answer time (s)"),
               ("max_total_s", "max answer time (s)"))


def _fmt(key: str, v) -> str:
    if v is None:
        return "-"
    return f"{v:.1f}" if key.endswith("_s") else f"{v * 100:.0f}%"


def scorecard(groups: dict, width: int = 13) -> str:
    names = list(groups)
    lines = ["metric".ljust(36) + "".join(n[:width - 1].rjust(width) for n in names),
             "questions (answerable)".ljust(36) + "".join(f"{g['questions']}({g['answerable']})".rjust(width) for g in groups.values())]
    for key, label in METRIC_ROWS:
        lines.append(label.ljust(36) + "".join(_fmt(key, g.get(key)).rjust(width) for g in groups.values()))
    return "\n".join(lines)


def scorecards(run: dict) -> str:
    cats = run["by_category"]
    names = list(cats)
    cat_tables = "\n\n".join(scorecard({n: cats[n] for n in names[i:i + 4]}) for i in range(0, len(names), 4))
    return ("OVERALL and per language\n" + scorecard({"all": run["overall"], **run["by_language"]}) +
            "\n\nper category\n" + cat_tables)


def compare_text(old: dict, new: dict, old_name: str) -> str:
    lines = [f"COMPARE answers with '{old_name}' ({old['run']['timestamp']}):", "", "metric".ljust(36) + "old".rjust(9) + "new".rjust(9)]
    for key, label in METRIC_ROWS:
        lines.append(label.ljust(36) + _fmt(key, old["overall"].get(key)).rjust(9) + _fmt(key, new["overall"].get(key)).rjust(9))
    old_q = {q["id"]: q for q in old["questions"]}
    lines += ["", "per question (old -> new):"]
    for r in new["questions"]:
        o = old_q.get(r["id"])
        lines.append(f"  {r['id']:>3}  {verdict(o) if o else '-':<22} -> {verdict(r)}")
    return "\n".join(lines)


def verdict(r: dict) -> str:
    c = r["checks"]
    return c["facts"]["verdict"] + (" (false refusal)" if c["false_refusal"] else "") if r["answerable"] else c["unanswerable"]["level"]


# --------------------------------------------------------------------------------------------------- the report

def wording_tally(results: list[dict]) -> dict:
    """Which "not found" wordings the answers used (the standard sentences count under their own text)."""
    tally: dict = {}
    for r in results:
        un = r["checks"].get("unanswerable")
        wording = (un or {}).get("wording") if un else (ac.not_found_wording(r["answer"]) if r["checks"]["false_refusal"] else None)
        if wording:
            tally.setdefault(wording, []).append(r["id"])
    return tally


def report_md(run: dict, cmp_text: str | None) -> str:
    r = run["run"]
    results = run["questions"]
    out = [f"# Answer-quality evaluation  {r['timestamp']}" + ("  (QUICK run: a subset of the set)" if r.get("quick") else ""), "",
           f"* question set: `{r['set']}` version **{r['set_version']}** ({len(results)} questions)",
           f"* git commit: {r['git']['commit']}{' (uncommitted changes present)' if r['git']['dirty'] else ''}",
           f"* database: {r['database']} (never the chatbot database); chat model **{run['settings']['chat_model']}**, "
           f"thinking {run['settings']['chat_think']}, context window {run['settings']['chat_num_ctx']}",
           f"* follow-up suggestions: {'OFF (not part of the evaluation)' if not run['settings'].get('followup_suggestions') else 'ON (' + str(run['settings']['followup_suggestions']) + ')'}",
           f"* total run time: {r['minutes']} minutes", "", "## Scorecard", "", "```", scorecards(run), "```", ""]
    out += ["## Unanswerable questions", ""]
    for q in (x for x in results if not x["answerable"]):
        u = q["checks"]["unanswerable"]
        out.append(f"* **Q{q['id']}** {q['question']}  ->  **{u['level']}**" + (f"  (wording: `{u['wording']}`)" if u["wording"] else ""))
        for s in u["context_sentences"]:
            out.append(f"    * mentions {u['forbidden_found']}: \"{s}\"")
    out += ["", "## Not-found wordings the model used", ""]
    tally = wording_tally(results)
    out += [f"* `{w}`: Q{', Q'.join(str(i) for i in ids)}" for w, ids in tally.items()] or ["* none"]
    urdu_en = [x["id"] for x in results if x["lang"] in ("ur", "mixed")
               and ac.norm(x["answer"]).rstrip(".") in {ac.norm(s).rstrip(".") for s in ac.STANDARD_ENGLISH}]
    urdu_std = [x["id"] for x in results if x["lang"] in ("ur", "mixed") and ac.language.is_urdu(x["answer"])
                and ac.is_standard_not_found(x["answer"])]
    out += ["", "## Standard not-found sentences (English and Urdu)", "",
            "The app writes these sentences itself (features/chat/scopes.py); the Urdu ones are used for an Urdu or mixed question:", ""]
    out += [f"* {en}  /  {ur}" for en, ur in zip(ac.STANDARD_ENGLISH, ac.STANDARD_NOT_FOUND[len(ac.STANDARD_ENGLISH):])]
    out += ["", f"Urdu / mixed questions answered with the Urdu sentence: {urdu_std or 'none'}; with the English sentence "
            f"(a language mistake): {urdu_en or 'none'}.", ""]
    regen = [x["id"] for x in results if x.get("regenerated")]
    out += ["## Language safety net", "", f"The answer was regenerated once for the language in {len(regen)} of "
            f"{sum(1 for x in results if x.get('model_calls'))} model answers: {['Q%d' % i for i in regen] or 'none'}.", ""]
    fired = [x for x in results if x.get("number_check")]
    out += ["## Number check", "", f"Fired in {len(fired)} of {sum(1 for x in results if x.get('model_calls'))} model answers; "
            f"sentences replaced by the source sentence: {sum(x['number_check'].get('replaced', 0) for x in fired)}, "
            f"removed: {sum(x['number_check'].get('removed', 0) for x in fired)}.", ""]
    for x in fired:
        record = x["number_check"]
        out.append(f"* **Q{x['id']}**: not in the sources: {record['unsupported']} -> {record.get('action')}; "
                   f"sentence(s): {record.get('sentences')}")
    out.append("")
    if cmp_text:
        out += ["## Comparison", "", "```", cmp_text, "```", ""]
    out += ["## Every question", ""]
    for q in results:
        c = q["checks"]
        t = q["times"]
        out += [f"### Q{q['id']}. {q['question']}", "",
                f"category {q['category']}, lang {q['lang']}, answerable {q['answerable']}: **{verdict(q)}**" +
                (f"; failures: {'; '.join(c['failures'])}" if c["failures"] else "; no failures"), ""]
        if q.get("history"):
            out += ["Earlier turns:"] + [f"> {h['role']}: {h['content']}" for h in q["history"]] + [""]
        if q.get("searched_as"):
            out += [f"Searched as: `{q['searched_as']}`", ""]
        if q["answerable"]:
            f = c["facts"]
            out.append(f"Facts: found {f['found']} of {len(q['answer_facts'])}" + (f", missing {f['missing']}" if f["missing"] else "")
                       + f" ({'; '.join(f'{n}: {v}' for n, v in f['matched'].items())})")
            if f.get("forbidden_hits"):
                out.append(f"**WRONG: the answer contains a forbidden value: {f['forbidden_hits']}**")
            ci = c["citations"]
            out.append(f"Sources shown: {ci['sources_shown']} ({', '.join(sorted({s['file_name'] for s in q['sources']})) or 'none'}); "
                       f"expected document among them: {'yes' if ci['cited_ok'] else 'NO'}; [n] markers in the text: {ci['markers']}")
        else:
            u = c["unanswerable"]
            out.append(f"Not-found wording: {u['wording'] or 'NONE'}; listed facts mentioned: {u['forbidden_found'] or 'none'}")
        out.append(f"Language: {c['language']['note']} (Arabic-script share {c['language']['share']}) -> {c['language']['ok']}")
        out.append(f"Search: {q['n_sent']} chunk(s) sent" + (f", best rerank score {q['best_rerank']}" if q["reranked"] else "") +
                   f"; prompt tokens {q['usage'].get('prompt_tokens', '-')}, answer tokens {q['usage'].get('answer_tokens', '-')}")
        out.append("Times (s): " + ", ".join(f"{k.replace('_s', '')} {v}" for k, v in t.items() if v is not None))
        out += ["", "Answer:", "", "```text", q["answer"] or "(empty)", "```", ""]
        if q.get("error"):
            out += [f"**ERROR:** {q['error']}", ""]
    return "\n".join(out)


# ---------------------------------------------------------------------------------------------------- the run

def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m backend.eval.answers", description=__doc__.split("\n\n")[0])
    ap.add_argument("--set", type=Path, default=config.DEFAULT_SET)
    ap.add_argument("--corpus", type=Path, default=config.CORPUS_DIR)
    ap.add_argument("--reingest", action="store_true")
    ap.add_argument("--only", "--ids", dest="only", help="only these question ids, e.g. 17,19,20 (a partial run; do not save a baseline from it)")
    ap.add_argument("--quick", action="store_true", help="only the questions marked quick in the set (the routine check)")
    ap.add_argument("--save-baseline", metavar="NAME")
    ap.add_argument("--compare", metavar="NAME")
    ap.add_argument("--config", action="append", default=[], metavar="NAME=VALUE", help="change a setting for this run only")
    args = ap.parse_args(argv)
    for stream in (sys.stdout, sys.stderr):
        stream.reconfigure(encoding="utf-8", errors="replace")
    config.settings.followup_suggestions = 0          # the evaluation does not test suggestions: no extra model call, no extra time
    apply_overrides(args.config)                      # (an explicit --config followup_suggestions=3 still wins)
    meta, rows = load_set(args.set)
    set_version = meta.get("set_version") or metrics.NO_VERSION
    if args.only and args.quick:
        raise SystemExit("Use --quick or --only, not both.")
    if args.quick:
        rows = metrics.quick_only(rows)
        if not rows:
            raise SystemExit("No question in this set is marked quick.")
    if args.only:
        wanted = {int(x) for x in args.only.split(",")}
        rows = [q for q in rows if q["id"] in wanted]
    missing = [q["id"] for q in rows if q["answerable"] and not q.get("answer_facts")]
    if missing:
        raise SystemExit(f"Questions {missing} have no answer_facts: this set is not an answer set.")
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
        raise SystemExit(f"Baseline '{args.save_baseline}' already exists; choose another name.")

    from backend.eval import corpus, db
    db.activate()
    if db.ensure_database():
        print(f"created the evaluation database '{config.EVAL_DATABASE}'")
    info = corpus.ingest(args.corpus, args.reingest)
    from backend.features.search import rerank
    rerank.warm_up()

    started = time.perf_counter()
    print(f"answering {len(rows)} questions (this is slow on a CPU) ...", flush=True)
    results = []
    for q in rows:
        r = run_question(q)
        results.append(r)
        print(f"  Q{q['id']:>2} {verdict(r):<22} {r['times']['total_s']:>7.1f} s  {q['question'][:60]}", flush=True)
    minutes = round((time.perf_counter() - started) / 60, 1)

    now = datetime.now(ZoneInfo(config.settings.display_timezone))
    run = {
        "run": {"kind": "answers", "timestamp": now.strftime("%Y-%m-%d %H:%M"), "git": git_state(), "set": str(args.set),
                "set_version": set_version, "set_sha256": hashlib.sha256(args.set.read_bytes()).hexdigest(),
                "database": config.EVAL_DATABASE, "minutes": minutes, "only": args.only, "quick": args.quick},
        "settings": {k: getattr(config.settings, k) for k in ANSWER_SETTINGS},
        "corpus": {k: info[k] for k in ("skipped", "seconds", "fingerprint")},
        "overall": summarize(results),
        "by_language": summarize_groups(results, lambda r: r["lang"]),
        "by_category": summarize_groups(results, lambda r: r["category"] or "none"),
        "questions": results,
    }
    cmp_text = compare_text(old, run, args.compare) if old else None
    folder = config.RESULTS_DIR / (now.strftime("%Y-%m-%d_%H%M") + "_answers" + ("_quick" if args.quick else ""))
    (folder / "answers").mkdir(parents=True, exist_ok=True)
    (folder / "results.json").write_text(json.dumps(run, indent=2, ensure_ascii=False), encoding="utf-8")
    (folder / "report.md").write_text(report_md(run, cmp_text), encoding="utf-8")
    for r in results:
        header = f"Q{r['id']}: {r['question']}\n{verdict(r)}\n\n"
        (folder / "answers" / f"{r['id']:02d}.txt").write_text(header + r["answer"] + "\n", encoding="utf-8")
    if args.save_baseline:
        config.BASELINE_DIR.mkdir(parents=True, exist_ok=True)
        (config.BASELINE_DIR / f"{args.save_baseline}.json").write_text(json.dumps(run, indent=2, ensure_ascii=False), encoding="utf-8")
        print(f"baseline saved: {config.BASELINE_DIR / (args.save_baseline + '.json')}")
    print("\n" + scorecards(run))
    if cmp_text:
        print("\n" + cmp_text)
    print(f"\nresults: {folder}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
