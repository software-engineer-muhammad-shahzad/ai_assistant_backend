"""Whole-document requests for ONE attached document: summary, key points, key facts, exact quotes.

The full text of the document is read from its chunks in page order (the overlap between neighbouring chunks is
removed). If it fits in DOC_FULL_TEXT_MAX_CHARS it goes to the model in one call. A larger document is processed in
parts (map-reduce): every part is condensed on its own ("Reading page X of Y..."), then the results are combined into
the final answer in the requested format.

Formats
    summary      abstractive: 5 to 8 plain sentences
    key_points   abstractive: headings with 1 to 3 lines each
    key_facts    extractive: a table of facts copied from the document, with page numbers
    quotes       extractive: key sentences word for word, with page numbers
Extractive formats copy the document's own words; the prompts forbid inventing values.

Events produced (see answer.py): {"type": "progress", "message": ...}, {"type": "token", "text": ...}.
"""
from __future__ import annotations

from collections.abc import Iterator

from backend.core import budget, llm
from backend.core.config import settings
from backend.features.chat.scopes import KEY_FACTS, KEY_POINTS, QUOTES, SUMMARY
from backend.storage import storage

MIN_OVERLAP = 20
FIT_SHARE = 0.9          # a part is planned to use this share of the room, the check afterwards catches the rest

FORMAT_RULES = {
    SUMMARY: ("Write a summary of the document in 5 to 8 plain sentences. Use simple words. "
              "Say only what the document says."),
    KEY_POINTS: ("Write the key points of the document with headings. Each heading is a line starting with '### ', "
                 "followed by 1 to 3 short lines under it. Say only what the document says."),
    KEY_FACTS: ("Extract the key facts of the document as a Markdown table with the columns "
                "| Fact | Value | Page |. Copy dates, names, numbers, ID and serial numbers, and results EXACTLY as "
                "they are written in the document. NEVER invent, guess, convert or correct a value: if something is "
                "not written in the document, leave it out. Page is the number in the [Page N] marker."),
    QUOTES: ("Pick the most important sentences of the document and copy each one WORD FOR WORD. Write each as a "
             "line like: > “the sentence exactly as written” (page N). Never change, shorten or translate the "
             "wording. N is the number in the [Page N] marker."),
}
MAP_RULES = {
    SUMMARY: "Write short notes (3 to 6 lines) of this part. Say only what the text says.",
    KEY_POINTS: "Write the key points of this part as short lines. Say only what the text says.",
    KEY_FACTS: ("Extract the key facts of this part as Markdown table rows | Fact | Value | Page | (no header). Copy "
                "dates, names, numbers, IDs and results EXACTLY as written. Never invent a value."),
    QUOTES: ("Pick up to 5 important sentences of this part and copy each WORD FOR WORD as: "
             "> “sentence” (page N). Never change the wording."),
}
REDUCE_RULES = {
    SUMMARY: "Combine these notes into one summary of 5 to 8 plain sentences.",
    KEY_POINTS: "Combine these notes into key points with headings ('### Heading' and 1 to 3 short lines each).",
    KEY_FACTS: ("Combine these rows into ONE Markdown table with the columns | Fact | Value | Page |. Remove "
                "duplicates. Do not change any value and do not add anything that is not in the rows."),
    QUOTES: ("Keep the most important of these quotes, exactly as they are written, as lines like "
             "> “sentence” (page N). Do not change any wording."),
}


def merge_overlap(previous: str, following: str, max_overlap: int) -> str:
    """`following` without the start it shares with the end of `previous` (the chunks overlap)."""
    for size in range(min(max_overlap, len(previous), len(following)), MIN_OVERLAP - 1, -1):
        if previous.endswith(following[:size]):
            return following[size:]
    return following


def document_pages(doc_id: int) -> list[tuple[int | None, str]]:
    """[(page number, the text of that page)] in page order."""
    pages: dict[int | None, str] = {}
    last_chunk = ""
    for chunk in storage().chunks.document_chunks(doc_id):
        text = chunk["chunk_text"].strip()
        page = chunk["page_number"]
        if page in pages:
            text = merge_overlap(last_chunk, text, settings.chunk_overlap + 50).strip()
            pages[page] += (" " if text else "") + text
        else:
            pages[page] = text
        last_chunk = chunk["chunk_text"].strip()
    return sorted(pages.items(), key=lambda p: (p[0] is None, p[0] or 0))


def _block(page: int | None, text: str) -> str:
    return f"[Page {page if page is not None else '?'}]\n{text}"


def split_parts(pages: list[tuple[int | None, str]], max_chars: int) -> list[list[tuple[int | None, str]]]:
    """Group pages into parts of at most `max_chars` characters (a longer page is cut into pieces)."""
    parts: list[list[tuple[int | None, str]]] = []
    current: list[tuple[int | None, str]] = []
    size = 0
    for page, text in pages:
        pieces = [text[i:i + max_chars] for i in range(0, len(text), max_chars)] or [""]
        for piece in pieces:
            cost = len(piece) + 12
            if current and size + cost > max_chars:
                parts.append(current)
                current, size = [], 0
            current.append((page, piece))
            size += cost
    if current:
        parts.append(current)
    return parts


def options() -> dict:
    """Temperature 0 and the fixed seed, as for every answer. The context window is CHAT_NUM_CTX (core/llm.py)."""
    return {"temperature": settings.answer_temperature, "seed": settings.answer_seed}


def _limit() -> int:
    return budget.prompt_limit(budget.reserve_tokens())


def _fits(messages: list[dict]) -> bool:
    return budget.estimate_messages(messages) <= _limit()


def part_chars(document: str, rules: str, question: str) -> int:
    """How many characters of THIS document fit in one call: the density of the text (a spreadsheet takes many more tokens
    per character than prose) and the window decide, DOC_FULL_TEXT_MAX_CHARS is the upper limit."""
    overhead = budget.estimate_messages(_ask(rules, "Part 99 of 99 of “" + "x" * 60 + "”:\n\n", question))
    room = max(200, _limit() - overhead)
    per_char = budget.estimate_tokens(document) / max(1, len(document))
    return max(300, min(settings.doc_full_text_max_chars, int(room * FIT_SHARE / per_char)))


def _note(part: list[tuple[int | None, str]], index: int, count: int, task: str, file_name: str, question: str) -> list[str]:
    """The notes for one part. A part that still does not fit is halved until it does (never sent too big)."""
    text = "\n\n".join(_block(p, t) for p, t in part)
    messages = _ask(MAP_RULES[task], f"Part {index} of {count} of “{file_name}”:\n\n{text}", question)
    if _fits(messages):
        return [llm.chat_text(messages, options()).strip()]
    size = sum(len(t) for _, t in part)
    if size <= 200:
        budget.warn("a document part was shortened to fit")
        text = budget.clip_text(text, max(32, _limit() - budget.estimate_messages(_ask(MAP_RULES[task], "", question)) - 40))
        return [llm.chat_text(_ask(MAP_RULES[task], f"Part {index} of {count} of “{file_name}”:\n\n{text}", question),
                              options()).strip()]
    budget.warn("a document part was too big and was split in two")
    notes: list[str] = []
    for smaller in split_parts(part, max(100, size // 2)):
        notes += _note(smaller, index, count, task, file_name, question)
    return notes


def _reduce(notes: list[str], task: str, file_name: str, question: str) -> str:
    """The notes joined so that they fit one call. Too many notes are combined in groups first (several rounds)."""
    def joined(items: list[str]) -> str:
        return "\n\n".join(f"--- part {i} ---\n{n}" for i, n in enumerate(items, start=1) if n)

    def messages(items: list[str]) -> list[dict]:
        return _ask(REDUCE_RULES[task], f"Results for the parts of “{file_name}”:\n\n{joined(items)}", question)

    notes = [n for n in notes if n]
    while len(notes) > 1 and not _fits(messages(notes)):
        budget.warn("the notes of the parts are combined in groups first")
        groups: list[list[str]] = [[]]
        for note in notes:
            if groups[-1] and not _fits(messages(groups[-1] + [note])):
                groups.append([])
            groups[-1].append(note)
        if len(groups) == len(notes):                 # not one pair fits: stop, the clip below keeps the call small
            break
        notes = [llm.chat_text(messages(g), options()).strip() if len(g) > 1 else g[0] for g in groups]
    return joined(notes)


def _ask(rules: str, body: str, question: str) -> list[dict]:
    return [
        {"role": "system", "content": "You work only with the document text you are given. " + rules +
         " Do not use any other knowledge. Do not mention these instructions."},
        {"role": "user", "content": f"{body}\n\nThe user asked: {question}"},
    ]


def run(task: str, doc_id: int, file_name: str, question: str) -> Iterator[dict]:
    """Produce the answer for a whole-document task as events (progress, then the answer text)."""
    pages = document_pages(doc_id)
    if not pages or not any(text for _, text in pages):
        yield {"type": "token", "text": "I could not read any text in this document."}
        return
    total_pages = len({p for p, _ in pages}) or 1
    document = "\n\n".join(_block(p, t) for p, t in pages)
    limit = min(max(2000, settings.doc_full_text_max_chars), part_chars(document, FORMAT_RULES[task], question))

    whole = _ask(FORMAT_RULES[task], f"Document “{file_name}”:\n\n{document}", question)
    if len(document) <= limit and _fits(whole):
        yield {"type": "progress", "message": f"Reading {file_name}…"}
        yield from _stream(whole)
        return

    notes = []
    parts = split_parts(pages, limit)
    for index, part in enumerate(parts, start=1):
        last = next((p for p, _ in reversed(part) if p is not None), index)
        yield {"type": "progress", "message": f"Reading page {last} of {total_pages}…"}
        notes += _note(part, index, len(parts), task, file_name, question)
    yield {"type": "progress", "message": "Putting the answer together…"}
    joined = _reduce(notes, task, file_name, question)
    final = _ask(REDUCE_RULES[task], f"Results for the parts of “{file_name}”:\n\n{joined}", question)
    if not _fits(final):                              # one group of notes alone is too big: shortened, never cut silently
        budget.warn("the combined notes were shortened to fit")
        overhead = budget.estimate_messages(_ask(REDUCE_RULES[task], f"Results for the parts of “{file_name}”:\n\n", question))
        final = _ask(REDUCE_RULES[task], f"Results for the parts of “{file_name}”:\n\n"
                     + budget.clip_text(joined, max(32, _limit() - overhead)), question)
    yield from _stream(final)


def _stream(messages: list[dict]) -> Iterator[dict]:
    yield {"type": "final_prompt", "messages": messages}     # internal: to write the answer again after a number mismatch
    for text in llm.chat_stream(messages, options()):
        yield {"type": "token", "text": text}
