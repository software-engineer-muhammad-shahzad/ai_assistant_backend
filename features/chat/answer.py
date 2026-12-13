"""Step 6: answer a question from the approved documents (RAG).

stream_answer() is a generator of EVENTS (plain dicts). The /api/chat route
sends each event to the browser as one line of JSON (newline-delimited JSON):

    {"type": "scope",   "label": "Policies / SOPs / Regulations / Directives + My documents", "selection": {...}, "files": [...], "task": null,
                 "suggestion": {"message": "Search only ...?", "sources": {...}} | null}
                                               (exactly where the question is searched; first when a plan is given)
    {"type": "table",   "title": "...", "columns": [...], "rows": [...]}   (future: records database)
    {"type": "progress", "message": "Reading page 3 of 12..."}   (whole-document requests only)
    {"type": "query",   "english": "...", "language": "urdu", "translation_ms": 1234}   (only for Urdu / mixed questions)
    {"type": "search_used", "text": "..."}   (internal: the question the search received, when it is not what the user typed;
                                                the route saves it with the answer and does NOT send it to the browser)
    {"type": "sources", "sources": [{"file_name", "page", "similarity", "text"}, ...]}
    {"type": "token",   "text": "..."}        (many, the answer word by word)
    {"type": "final_answer", "text": "..."}    (only when the answer was changed after it was streamed: regenerated for its
                                                language, or for a number the sources do not say; it replaces the streamed text)
    {"type": "number_check", "record": {...}}  (internal: a number mismatch, saved with the answer; not sent to the browser)

A sentence with a number is released only when the sources say that number (features/chat/number_guard.py).
    {"type": "done"}                           (the ANSWER is complete: the route saves it now)
    {"type": "followups", "questions": [...]}  (only when there are suggestions; arrives AFTER done, when the extra model call
                                                is finished: the answer never waits for it)
    {"type": "error",   "message": "..."}      (last event when something failed)

Order: query (when translated), sources, then tokens, then final_answer (when any), then done, then followups (when any).
"""
from __future__ import annotations

import sys
import time
from collections.abc import Iterator

from backend.core import budget, llm, prompts
from backend.core.config import settings
from backend.features.chat import condense, docqa, followups, language, number_guard, records, scopes, second_chance, suggest, translate
from backend.features.chat import sources as source_selection
from backend.core.embeddings import EmbeddingError
from backend.features.search.selection import Selection, select_chunks

HISTORY_MESSAGES = 6          # last messages of the conversation sent to the model
MAX_HISTORY_CHARS = 1500      # per history message, so the prompt fits num_ctx
SOURCE_PREVIEW_CHARS = 1200   # text shown when a source chip is expanded (a whole chunk,
                              # so the reader can find the evidence for the answer)


def llm_options() -> dict:
    """For the answer: ANSWER_TEMPERATURE (0) and ANSWER_SEED, so the same question with the same sources gives the same
    answer. The context window is CHAT_NUM_CTX, set for every call in core/llm.py."""
    return {"temperature": settings.answer_temperature, "seed": settings.answer_seed}


def _rank_key(chunk: dict):
    """Higher = more important. The lowest is dropped first when the prompt is too big."""
    return (chunk.get("rrf_score") or 0.0, chunk.get("vector_similarity") or chunk.get("similarity") or 0.0)


def fit_messages(question: str, chunks: list[dict], history: list[dict], english_query: str | None = None,
                 non_english: bool = False, kind: str = "all", file_name: str | None = None,
                 wanted: str | None = None, retry: bool = False, extra_rule: str = "") -> tuple[list[dict], list[dict]]:
    """(messages, chunks used): the prompt, shortened when it would not fit the window. Nothing is cut silently.

    Order: 1. the oldest history messages go, 2. the lowest-ranked chunks go (the best one always stays),
    3. only then the text of the last chunk and the question are shortened. Every step is logged as a warning."""
    limit = budget.prompt_limit(budget.reserve_tokens())
    history = _clean_history(history)
    chunks = list(chunks)

    def build() -> list[dict]:
        return build_messages(question, chunks, history, english_query, non_english, kind, file_name, wanted, retry, extra_rule)

    messages = build()
    if budget.estimate_messages(messages) <= limit:
        return messages, chunks
    dropped_history = dropped_chunks = 0
    while history and budget.estimate_messages(messages) > limit:
        history.pop(0)
        dropped_history += 1
        messages = build()
    while len(chunks) > 1 and budget.estimate_messages(messages) > limit:
        chunks.remove(min(chunks, key=_rank_key))
        dropped_chunks += 1
        messages = build()
    clipped = False
    if budget.estimate_messages(messages) > limit:             # one chunk and the question alone are still too big
        clipped = True
        overhead = budget.estimate_messages(build_messages("", [{**chunks[0], "chunk_text": ""}], [], english_query,
                                                           non_english, kind, file_name, wanted, retry, extra_rule))
        room = max(64, limit - overhead)
        question = budget.clip_text(question, room // 3)
        chunks[0] = {**chunks[0], "chunk_text": budget.clip_text(chunks[0]["chunk_text"],
                                                                 max(32, room - budget.estimate_tokens(question)))}
        messages = build()
    parts = []
    if dropped_history:
        parts.append(f"{dropped_history} oldest history message(s) left out")
    if dropped_chunks:
        parts.append(f"{dropped_chunks} lowest-ranked chunk(s) left out")
    if clipped:
        parts.append("the text of the last chunk / the question was shortened")
    budget.warn("; ".join(parts) + f" (prompt limit {limit} tokens)")
    return messages, chunks

NOT_FOUND = "I could not find this in the approved documents."

PROMPT_PARTS = prompts.sections("answer.txt", ("system", "language-urdu", "language-english", "language-retry-urdu",
                                               "language-retry-english", "number-retry"))   # a missing part stops the server at start-up
SYSTEM_PROMPT = PROMPT_PARTS["system"]


KIND_NOT_FOUND_RULE = {
    "single": ('The context is ONE document that the user selected ("{file}"). If the answer is not in the context, '
               'reply with one short sentence that names what was asked: "This document does not mention <the topic>." '
               "Never use knowledge from anywhere else."),
    "selected": ('The context comes only from the documents the user selected. If the answer is not in the context, reply '
                 'with one short sentence: "The selected documents do not mention <the topic>." '
                 "Never use knowledge from anywhere else."),
    "mine": ('The context comes only from the user\'s own uploaded documents. If the answer is not in the context, '
             'reply with one short sentence: "Your uploaded documents do not mention <the topic>."'),
    "knowledge": ('The context comes only from the organization\'s policies, SOPs, regulations and directives. If the answer is not '
                  'in the context, reply with one short sentence: "The policies, SOPs, regulations and directives do not '
                  'mention <the topic>."'),
}


def system_prompt(kind: str = "all", file_name: str | None = None) -> str:
    """The rules for the model. For a narrowed selection the "not found" sentence names it."""
    if kind not in KIND_NOT_FOUND_RULE:
        return SYSTEM_PROMPT
    base = SYSTEM_PROMPT.replace(
        "If the answer is not in the context, say you could not find it in the approved documents. ", "")
    return base + " " + KIND_NOT_FOUND_RULE[kind].format(file=file_name or "")


ANSWER_IN_OTHER_LANGUAGE = (
    "Answer language: the question is not in English or Urdu. Write your whole answer in the same language as the question. "
    "Keep technical terms, acronyms, numbers and document names in English."
)


def language_rule(wanted: str, kind: str = "all", retry: bool = False) -> str:
    """The language instruction. It is the LAST instruction before the question (see build_messages)."""
    if wanted == language.OTHER:
        return ANSWER_IN_OTHER_LANGUAGE
    part = ("language-retry-" if retry else "language-") + wanted
    return PROMPT_PARTS[part].replace("{not_found}", scopes.not_found_text(kind, urdu=True))


def _clean_history(history: list[dict]) -> list[dict]:
    """Keep the last messages, only valid roles, trimmed in length."""
    cleaned = []
    for item in history[-HISTORY_MESSAGES:]:
        role = item.get("role")
        content = str(item.get("content", "")).strip()
        if role in ("user", "assistant") and content:
            if role == "assistant":
                content = followups.clean_message(content)    # the suggestions are never sent back
            if content:
                cleaned.append({"role": role, "content": content[:MAX_HISTORY_CHARS]})
    return cleaned


def build_messages(
    question: str, chunks: list[dict], history: list[dict], english_query: str | None = None,
    non_english: bool = False, kind: str = "all", file_name: str | None = None,
    wanted: str | None = None, retry: bool = False, extra_rule: str = "",
) -> list[dict]:
    """System message, recent history, then the context, the language rule and the question.

    For an Urdu / mixed question the English meaning is added to help the model. `wanted` is the language of the
    answer (language.wanted(); None = English for a non-English question, nothing for an English one); its rule is
    the last instruction before the question, so it wins over the language of the earlier messages."""
    context = "\n\n".join(
        f"[{i}] {c['file_name']}, page {c['page_number']}\n{c['chunk_text']}"
        for i, c in enumerate(chunks, start=1)
    )
    if wanted is None and non_english:
        wanted = language.ENGLISH
    rule = f"{language_rule(wanted, kind, retry)}\n\n" if wanted else ""
    if extra_rule:
        rule += f"{extra_rule}\n\n"
    user_message = f"Context:\n{context}\n\n{rule}Question: {question}"
    system = system_prompt(kind, file_name)
    if non_english and english_query:
        user_message += f"\n(The same question in English: {english_query})"
    return [
        {"role": "system", "content": system},
        *_clean_history(history),
        {"role": "user", "content": user_message},
    ]


def _source(chunk: dict) -> dict:
    text = " ".join(chunk["chunk_text"].split())
    if len(text) > SOURCE_PREVIEW_CHARS:
        text = text[:SOURCE_PREVIEW_CHARS].rstrip() + "…"
    return {
        "doc_id": chunk.get("doc_id"),
        "chunk_id": chunk.get("chunk_id"),
        "file_name": chunk["file_name"],
        "page": chunk["page_number"],
        "similarity": chunk["similarity"],
        "text": text,
    }


def _log(line: str) -> None:
    """Print to the server terminal (never crash on characters the console cannot show)."""
    encoding = sys.stdout.encoding or "utf-8"
    print(line.encode(encoding, "replace").decode(encoding), flush=True)


def _num(value, fmt: str, width: int) -> str:
    return format(value, fmt).rjust(width) if value is not None else "-".rjust(width)


def _rank(value) -> str:
    return (f"#{value}" if value is not None else "-").ljust(3)


def _log_selection(question: str, selection: Selection, tr: translate.Translation | None = None) -> None:
    """Show in the terminal what was found, what was kept, and what is sent to the LLM."""
    s = selection
    _KW = ".3f"                                                     # a keyword score is a rank from 0 to 1
    _log("")
    _log(f"[chat] question: {question[:120]}")
    if tr is not None:
        _log(f"[chat] language: {tr.language}")
        if tr.language != "english":
            if tr.english_query:
                _log(f"[chat] English search query: {tr.english_query}  (translation took {tr.seconds:.2f} s)")
                _log("[chat] searching with BOTH the original question and the English query (merged with RRF)")
            else:
                _log(f"[chat] translation failed ({tr.error}) after {tr.seconds:.2f} s: "
                     "searching with the original question only")
    if s.rerank_note:
        _log(f"[chat] WARNING: reranker not used ({s.rerank_note}): the normal ranking was used")
    _log(
        f"[chat] mode: {s.mode} | {s.fetched} candidate(s) found "
        + (f"(RERANK_CANDIDATES={settings.rerank_candidates})" if s.reranked else f"(SEARCH_TOP_K={settings.search_top_k} per search)")
        + f" | best vector similarity {_num(s.best_vector, '.3f', 0)}"
        f" | top keyword score {_num(s.top_keyword, _KW, 0)}"
    )
    if s.reranked:
        _log(f"[chat] reranker: best score {_num(s.best_rerank, '.3f', 0)} (RERANK_MIN_SCORE {settings.rerank_min_score}); "
             f"keeps the best {settings.rerank_top_k}"
             + (f", at most {settings.rerank_max_per_doc} per document" if settings.rerank_max_per_doc else "")
             + f"; plus the neighbour of the best; at most {settings.max_chunks} chunk(s)")
    elif s.answers_because:
        _log(
            f"[chat] can answer because: {s.answers_because}"
            f" (MIN_SIMILARITY {settings.min_similarity}, PG_KEYWORD_MIN_RANK {settings.pg_keyword_min_rank})"
        )
        cut = f"vector similarity >= {s.cutoff:.3f} (best - RELATIVE_GAP {settings.relative_gap}, not below {settings.min_similarity})" \
            if s.cutoff is not None else "no vector similarity"
        _log(
            f"[chat] keep: {cut} OR keyword top {settings.keyword_keep_top};"
            f" plus the neighbour of the best; at most {settings.max_chunks} chunk(s)"
        )
    for i, r in enumerate(s.report, start=1):
        label = " +" if r.get("extra") else f"{i:>2}"  # "+" = added by the neighbour rule
        why = f" ({r['reason']})" if r.get("reason") else ""
        _log(
            f"[chat]  {label}. " + (f"rerank {_num(r.get('rerank_score'), '.3f', 5)} | " if s.reranked else "")
            + f"vec {_num(r['vector_similarity'], '.3f', 5)} {_rank(r['vector_rank'])}"
            f" | kw {_num(r['keyword_score'], _KW, 5)} {_rank(r['keyword_rank'])}"
            f" | rrf {_num(r['rrf_score'], '.5f', 7)}"
            f" | {r['file_name']} | page {r['page_number']} | chunk {r['chunk_index']}"
            f" | {r['decision']}{why}"
        )
    if s.chunks:
        order = ", ".join(f"p.{c['page_number']}#{c['chunk_index']}" for c in s.chunks)
        _log(f"[chat] -> sending {len(s.chunks)} chunk(s) to the LLM, in reading order: {order}")
    else:
        _log(
            (f"[chat] -> nothing passed (best reranker score {_num(s.best_rerank, '.3f', 0)}"
             f" < RERANK_MIN_SCORE {settings.rerank_min_score}): the LLM will NOT be called" if s.reranked and s.best_rerank is not None
             else f"[chat] -> nothing passed (best vector similarity {_num(s.best_vector, '.3f', 0)}"
                  f" < {settings.min_similarity} and top keyword score {_num(s.top_keyword, _KW, 0)}"
                  f" < {settings.pg_keyword_min_rank}): the LLM will NOT be called")
        )
    t = s.timings
    stages = " | ".join(
        f"{name} {t[name]:.1f}" for name in ("embed", "vector", "keyword", "trigram", "fill", "merge", "rerank", "neighbour", "total")
        if name in t
    )
    _log(f"[chat] timings (ms): {stages}")


def _whole_document_source(doc: dict) -> dict:
    return {"doc_id": doc["doc_id"], "chunk_id": None, "file_name": doc["file_name"], "page": None, "similarity": None,
            "whole_document": True, "text": "The whole document was read to write this answer."}


def wants_suggestions(answer: str) -> bool:
    """Will a suggestions call follow this answer? (switched on, and not a "not found" answer)"""
    return followups.enabled() and not followups.not_found_answer(answer)


def _regenerate(question: str, chunks: list[dict], history: list[dict], tr: translate.Translation,
                plan: source_selection.Plan, wanted: str, retry: bool = True, extra_rule: str = "") -> str | None:
    """ONE more answer with a stronger instruction (language: `retry`; numbers: `extra_rule`): the clean answer, or None
    if it failed. Nothing of it is shown while it is written."""
    try:
        messages, _ = fit_messages(question, chunks, history, tr.english_query, non_english=tr.language != "english",
                                   kind=plan.kind, file_name=plan.files[0]["file_name"] if plan.single_document else None,
                                   wanted=wanted, retry=retry, extra_rule=extra_rule)
    except Exception as exc:
        _log(f"[chat] WARNING: the regeneration failed: {exc}")
        return None
    return _hidden_answer(messages, llm_options())


def _hidden_answer(messages: list[dict], options: dict) -> str | None:
    stream = None
    try:
        block = followups.BlockFilter()
        stream = llm.chat_stream(messages, options, {})
        for text in stream:
            block.feed(text)
        block.finish()
        return block.text
    except Exception as exc:
        _log(f"[chat] WARNING: the regeneration failed: {exc}")
        return None
    finally:
        close = getattr(stream, "close", None)
        if close:
            try:
                close()
            except Exception:
                pass


def number_rule(values: list[str]) -> str:
    return PROMPT_PARTS["number-retry"].replace("{values}", "; ".join(values))


def _gated(gate: number_guard.Gate, text: str) -> Iterator[dict]:
    out = gate.feed(text)
    if out:
        yield {"type": "token", "text": out}


def _gate_end(gate: number_guard.Gate) -> Iterator[dict]:
    out = gate.finish()
    if out:
        yield {"type": "token", "text": out}


def _settle(clean: str, facts: number_guard.Sources, wanted: str, not_found: str, regenerate) -> Iterator[dict]:
    """The number check of a finished answer (yields the record; returns the outcome)."""
    bad = number_guard.bad_sentences(clean, facts)
    if bad:      # recorded at once, so it is saved even when the user presses Stop while the answer is written again
        yield {"type": "number_check", "record": {"unsupported": number_guard.labels([v for _, f in bad for v in f]),
                                                  "action": "stopped"}}
    outcome = number_guard.settle(clean, facts, wanted, not_found, regenerate, _log)
    if outcome.record:
        yield {"type": "number_check", "record": outcome.record}
    return outcome


def _task_answer(question: str, plan: source_selection.Plan, note: str) -> Iterator[dict]:
    """A whole-document task for the selected document(s), with the same number check as every other answer."""
    wanted = language.wanted(translate.detect_language(question))
    answer, changed = note, False
    for position, doc in enumerate(plan.files):
        if len(plan.files) > 1:        # several documents: one part per document, with a heading
            heading = ("\n\n" if position else "") + f"## {doc['file_name']}\n\n"
            answer += heading
            yield {"type": "token", "text": heading}
        facts = number_guard.Sources([number_guard.Passage(doc["file_name"], page, text)
                                      for page, text in docqa.document_pages(doc["doc_id"])], question)
        gate = number_guard.Gate(facts)
        text, final_messages = "", None
        for event in docqa.run(plan.task, doc["doc_id"], doc["file_name"], question):
            if event["type"] == "final_prompt":
                final_messages = event["messages"]
            elif event["type"] == "token":
                text += event["text"]
                yield from _gated(gate, event["text"])
            else:
                yield event
        yield from _gate_end(gate)

        def again(values: list[str], messages=final_messages) -> str | None:
            if messages is None:
                return None
            last = {**messages[-1], "content": messages[-1]["content"] + "\n\n" + number_rule(values)}
            return _hidden_answer([*messages[:-1], last], docqa.options())

        outcome = yield from _settle(text, facts, wanted, plan.not_found_in(wanted == language.URDU), again)
        answer += outcome.text
        changed = changed or outcome.changed or gate.blocked
    if changed:
        yield {"type": "final_answer", "text": answer}


def stream_answer(
    question: str, history: list[dict] | None = None, owner_user: str | None = None,
    plan: source_selection.Plan | None = None, shown: list[str] | None = None,
) -> Iterator[dict]:
    """Search the documents the user selected ("Search in"), then stream the model's answer as events."""
    question = question.strip()
    asked_at = time.perf_counter()
    announce = plan is not None          # the chat route always gives a plan; a plain call searches everything
    plan = plan or source_selection.Plan()
    if announce:
        yield plan.event()
    _log(f"[chat] searching in: {plan.label}" + (f" | task: {plan.task}" if plan.task else "")
         + (" | records" if plan.records else "") + (f" | BLOCKED: {plan.blocked}" if plan.blocked else ""))

    # A request that cannot be done (too many documents for a summary): say so, do not search.
    if plan.blocked:
        yield {"type": "sources", "sources": []}
        yield {"type": "token", "text": plan.message}
        yield {"type": "done"}
        return

    # The records database is not connected yet. With documents selected too, the answer follows the note.
    note = ""
    if plan.records:
        if not records.available() and not plan.has_documents:
            yield {"type": "sources", "sources": []}
            yield {"type": "token", "text": records.NOT_CONNECTED}
            yield {"type": "done"}
            return
        if not records.available():
            note = records.NOT_CONNECTED + "\n\n"
        else:
            table = records.query_catalog(question, owner_user or "")
            if table:
                yield {"type": "table", **table}
            elif not plan.has_documents:
                yield {"type": "sources", "sources": []}
                yield {"type": "token", "text": "No query in the records catalog fits this question."}
                yield {"type": "done"}
                return
    if note:
        yield {"type": "token", "text": note}

    # A whole-document request for the selected document(s): read all of each (in parts when it is long).
    if plan.task:
        yield {"type": "sources", "sources": [_whole_document_source(d) for d in plan.files]}
        try:
            yield from _task_answer(question, plan, note)
            _log(f"[chat] whole-document {plan.task} finished after {time.perf_counter() - asked_at:.1f} s")
            yield {"type": "done"}
        except GeneratorExit:
            _log(f"[chat] stopped by the user after {time.perf_counter() - asked_at:.1f} s")
            raise
        except Exception as exc:
            yield {"type": "error", "message": f"The AI model '{settings.chat_model}' could not answer: {exc}"}
        return

    if not plan.has_documents:
        yield {"type": "sources", "sources": []}
        yield {"type": "done"}
        return

    # 0. What the search receives. A chat with earlier messages: a follow-up ("And for alkalis?") is rewritten into a complete
    #    question first (features/chat/condense.py; Urdu / mixed -> English in the same call). Otherwise, as always: an Urdu /
    #    mixed question gets an English search query (retrieval only) and an English question is not changed and costs no model call.
    prepared = condense.prepare(question, history)
    tr = prepared.translation
    if tr.english_query:
        yield {"type": "query", "english": tr.english_query, "language": tr.language,
               "translation_ms": round(tr.seconds * 1000)}
    if prepared.search_used:
        yield {"type": "search_used", "text": prepared.search_used}      # for the saved chat only; the route does not send it on
    if prepared.condensed:
        _log(f"[chat] follow-up rewritten for the search ({prepared.condense_seconds:.1f} s): {prepared.search_text}")

    # 1. Search and choose the chunks (needs Ollama for the embedding and PostgreSQL
    #    for the vectors). See backend/features/search/selection.py for the rules.
    try:
        selection = select_chunks(prepared.search_text, owner_user, prepared.english_query, scope=plan.filter,
                                  relaxed=plan.single_document)
        # A weak search is tried once more with a cleaned-up question (typos, "tell me ...").
        selection = second_chance.improve(selection, prepared.search_text, select_chunks, owner_user, plan.filter)
    except EmbeddingError as exc:
        yield {"type": "error", "message": f"The AI service (Ollama) is not available: {exc}"}
        return
    except Exception as exc:
        yield {"type": "error", "message": f"The database search failed: {exc}"}
        return

    # 2. Show in the terminal what was chosen, before anything goes to the LLM.
    chunks = selection.chunks
    if selection.second_chance and selection.second_chance["used"]:
        yield {"type": "search_used", "text": selection.second_chance["query"]}   # saved as the chat's search_query
    _log_selection(question, selection, tr)
    wanted = language.wanted(tr.language)            # the language of the CURRENT question decides (ANSWER_LANGUAGE)
    _log(f"[chat] the answer will be written in: {wanted} (ANSWER_LANGUAGE={settings.answer_language})")
    if not chunks:
        # Do not call the LLM at all.
        yield {"type": "sources", "sources": []}
        yield {"type": "token", "text": plan.not_found_in(wanted == language.URDU)}      # the sentence in the language of the question
        yield {"type": "done"}
        return

    # 3. Fit the prompt into the context window (history first, then the lowest-ranked chunks), then show the
    #    sources that are really used, and ask the chat model.
    messages, chunks = fit_messages(question, chunks, history or [], tr.english_query,
                                    non_english=tr.language != "english", kind=plan.kind,
                                    file_name=plan.files[0]["file_name"] if plan.single_document else None, wanted=wanted)
    yield {"type": "sources", "sources": [_source(c) for c in chunks]}
    stream = None
    block = followups.BlockFilter()      # hides the <followups> block from the user
    facts = number_guard.Sources([number_guard.Passage(c["file_name"], c["page_number"], c["chunk_text"]) for c in chunks],
                                 question, tr.english_query)
    gate = number_guard.Gate(facts)      # a sentence with a number is shown only when the sources say it
    llm_started = time.perf_counter()
    first_word_at: float | None = None
    _log(f"[chat] chat model: {settings.chat_model} | thinking: {llm.think_label()} "
         "| waiting for the first answer word (the thinking is never shown or logged)")
    try:
        usage: dict = {}
        stream = llm.chat_stream(messages, llm_options(), usage)     # yields the answer text only
        for text in stream:
            if first_word_at is None:
                first_word_at = time.perf_counter()
                _log(f"[chat] first answer word after {first_word_at - asked_at:.1f} s "
                     f"(model thinking + prompt: {first_word_at - llm_started:.1f} s)")
            visible = block.feed(text)
            if visible:
                yield from _gated(gate, visible)
        finished_at = time.perf_counter()
        _log(f"[chat] answer finished | model {settings.chat_model} | thinking {llm.think_label()} "
             f"| prompt tokens {usage.get('prompt_tokens', 'unknown')} "
             f"| first word {(first_word_at or finished_at) - asked_at:.1f} s "
             f"| total {finished_at - asked_at:.1f} s")
        tail = block.finish()
        if tail:
            yield from _gated(gate, tail)
        yield from _gate_end(gate)
        clean = block.text
        # Safety net: the finished answer must be in the language of the question. A mismatch is regenerated ONCE with a
        # stronger instruction (never in a loop); the browser then replaces the streamed text with the new answer.
        replaced = False
        if language.mismatch(wanted, clean):
            _log(f"[chat] LANGUAGE MISMATCH: the answer should be {wanted} but its Urdu-script share is "
                 f"{language.arabic_share(clean):.2f}: regenerating once with a stronger instruction")
            again = _regenerate(question, chunks, history or [], tr, plan, wanted)
            if again is None:
                _log("[chat] the regenerated answer failed: the first answer stays")
            elif language.mismatch(wanted, again):
                _log("[chat] the regenerated answer is still in the wrong language: the first answer stays")
            else:
                _log("[chat] the regenerated answer has the right language: it replaces the first one")
                clean, replaced = again, True
        history_sent = history or []
        outcome = yield from _settle(
            clean, facts, wanted, plan.not_found_in(wanted == language.URDU),
            lambda values: _regenerate(question, chunks, history_sent, tr, plan, wanted, retry=False, extra_rule=number_rule(values)))
        clean = outcome.text
        if replaced or outcome.changed or gate.blocked:
            yield {"type": "final_answer", "text": note + clean}
        yield {"type": "done"}              # the answer is complete: it is saved and the Stop button goes off NOW
        # The suggestions come afterwards, from their own short call (a little randomness, the passages of this answer, never a
        # repeat of one already shown in the chat). A "not found" answer gets none. A failure here changes nothing else.
        if wants_suggestions(clean):
            started_at = time.perf_counter()
            questions = suggest.normal(question, clean, [c["chunk_text"] for c in chunks], shown or [], wanted == language.URDU)
            _log(f"[chat] follow-up suggestions ({time.perf_counter() - started_at:.1f} s): {questions if questions else 'none'}")
            if questions:
                yield {"type": "followups", "questions": questions}
    except GeneratorExit:
        _log(f"[chat] stopped by the user after {time.perf_counter() - asked_at:.1f} s")
        raise  # the browser stopped the answer
    except Exception as exc:
        yield {
            "type": "error",
            "message": f"The AI model '{settings.chat_model}' could not answer: {exc}",
        }
    finally:
        # Closing the stream tells Ollama to stop generating (frees the CPU).
        close = getattr(stream, "close", None)
        if close:
            try:
                close()
            except Exception:
                pass
