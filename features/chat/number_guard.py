"""The safety net for numbers: nothing with a number is shown before the sources were checked for it.

While the answer streams
    text without a number is released word by word, as before;
    a sentence with a number is released only when it is complete AND every value in it is in the sources
    (features/chat/numbers.py). At the first unsupported value nothing more is released.
Then
    1. the answer is written ONCE more with a strict instruction that names the unsupported value(s);
    2. if that is still not supported, every affected sentence is replaced by the exact sentence of the source (with its
       file and page), or removed when no source sentence fits. Only readable prose is quoted: when the fitting source text
       is a table / spreadsheet row, the sentence is dropped and one short line says the value is not stated.
Every mismatch is logged ("NUMBER MISMATCH") and returned as a record that is saved with the message.
"""
from __future__ import annotations

import re
from collections.abc import Callable
from dataclasses import dataclass

from backend.features.chat import language, numbers

Log = Callable[[str], None]

REGENERATED, REPLACED = "regenerated", "replaced"


@dataclass
class Passage:
    file_name: str
    page: int | None
    text: str


class Sources:
    """What was sent to the model: the values in it and its sentences."""

    def __init__(self, passages: list[Passage], question: str = "", english_query: str | None = None) -> None:
        self.passages = passages
        self.question = question
        self.english_query = english_query or ""
        self.values = [v for p in passages for v in numbers.source_values(p.text)]

    def unsupported(self, sentence: str) -> list[numbers.Value]:
        if sentence.lstrip().startswith("|"):          # a table row: its last cell may be the page number of the fact
            cells = sentence.strip().strip("|").split("|")
            pages = {str(p.page) for p in self.passages}
            last = re.findall(r"\d+", cells[-1])
            if len(cells) > 1 and last and re.fullmatch(r"[\d\s,]+", cells[-1]) and set(last) <= pages:
                sentence = "|".join(cells[:-1])
        return numbers.unsupported(sentence, self.values, self.question)

    def best_sentence(self, sentence: str, bad: list[numbers.Value]) -> tuple[str, Passage] | None:
        """The source sentence that is about the same thing as `sentence` and has a value of the same unit."""
        units = {v.unit for v in bad if v.unit}
        dates = all(v.kind == "date" for v in bad)          # a wrong date is replaced only by a sentence with a date
        wanted = _words(f"{sentence} {self.question} {self.english_query}")
        best: tuple[tuple, str, Passage] | None = None
        for rank, passage in enumerate(self.passages):
            for candidate in numbers.source_sentences(passage.text):
                values = numbers.extract(candidate)
                if (not values or (units and not units & {v.unit for v in values})
                        or (dates and not any(v.kind == "date" for v in values))):
                    continue
                shared = len(wanted & _words(candidate))
                if shared < (1 if units else 2):       # without a unit to go by, one common word is not enough
                    continue
                key = (shared, any(v.qualifier for v in values), -rank, -len(candidate))
                if best is None or key > best[0]:
                    best = (key, candidate, passage)
        return (best[1], best[2]) if best else None


_STOP = set("the a an and or of to in on for with is are be if it this that your you do does what when how should must can "
            "کی کا کے کو میں سے اور ہے ہیں کیا پر تو یہ وہ اگر".split())


def _words(text: str) -> set[str]:
    words = re.findall(r"[^\W\d_]+", (text or "").lower())
    return {w[:-1] if len(w) > 3 and w.endswith("s") else w for w in words if len(w) > 1 and w not in _STOP}


class Gate:
    """Feed the visible answer in pieces; get back what may be shown now."""

    def __init__(self, sources: Sources) -> None:
        self.sources = sources
        self.blocked = False
        self._pending = ""          # not released yet
        self._shown = ""            # the released start of the sentence that is still being written

    def _check(self, sentence: str) -> bool:
        return not self.sources.unsupported(sentence)

    def feed(self, piece: str) -> str:
        if self.blocked:
            return ""
        self._pending += piece
        out = ""
        while (end := numbers.sentence_end(self._pending)) is not None:
            head, rest = self._pending[:end], self._pending[end:]
            if not self._check(self._shown + head):
                self.blocked = True
                return out
            out += head
            self._pending, self._shown = rest, ""
        if self._pending and not numbers.has_number(self._shown + self._pending):
            cut = max(self._pending.rfind(" "), self._pending.rfind("\t"))     # whole words only ("fif" may become "fifteen")
            if cut > 0:
                out += self._pending[:cut]
                self._shown += self._pending[:cut]
                self._pending = self._pending[cut:]
        return out

    def finish(self) -> str:
        if self.blocked or not self._pending:
            return ""
        if not self._check(self._shown + self._pending):
            self.blocked = True
            return ""
        out, self._pending = self._pending, ""
        return out


def bad_sentences(answer: str, sources: Sources) -> list[tuple[str, list[numbers.Value]]]:
    return [(s, bad) for s in numbers.split_sentences(answer) if (bad := sources.unsupported(s))]


def readable(text: str) -> bool:
    """Is a source text a sentence a person can read, not a table / spreadsheet row or a list of values?"""
    if "|" in text or "\t" in text or re.search(r"\d\d:\d\d:\d\d", text):
        return False
    tokens = text.split()
    words = [t for t in tokens if any(c.isalpha() for c in t) and not any(c.isdigit() for c in t)]
    return len(words) >= 3 and len(words) >= 0.6 * len(tokens)


# said once when a sentence is dropped because its source is a table: (a date, any other value)
NOT_STATED = {
    language.URDU: ("(درست تاریخ دستاویزات میں درج نہیں ہے؛ حوالہ دیکھیں۔)",
                    "(درست مقدار دستاویزات میں درج نہیں ہے؛ حوالہ دیکھیں۔)"),
    language.ENGLISH: ("(The exact date is not stated in the documents; see the source.)",
                       "(The exact value is not stated in the documents; see the source.)"),
}

INTRO = {language.URDU: "دستاویز میں لکھا ہے:", language.ENGLISH: "The document says:"}


def repair(answer: str, sources: Sources, wanted: str, not_found: str) -> tuple[str, int, int]:
    """(the answer with every unsupported sentence replaced by the source's own sentence, replaced, removed)."""
    intro = INTRO.get(wanted, INTRO[language.ENGLISH])
    out: list[str] = []
    after_table: list[str] = []
    used: set[str] = set()
    noted = False
    replaced = removed = 0
    for sentence in numbers.split_sentences(answer):
        bad = sources.unsupported(sentence)
        if not bad:
            out.append(sentence)
            continue
        found = sources.best_sentence(sentence, bad)
        if found is None:
            removed += 1
            continue
        if not readable(found[0]):              # a table row is not quoted: drop the sentence and say so, once
            removed += 1
            if not noted:
                noted = True
                date_note, value_note = NOT_STATED.get(wanted, NOT_STATED[language.ENGLISH])
                line = (date_note if all(v.kind == "date" for v in bad) else value_note) + "\n"
                if sentence.lstrip().startswith("|"):
                    after_table.append(line)
                else:
                    if out and not out[-1].endswith("\n"):
                        out[-1] = out[-1].rstrip() + "\n"
                    out.append(line)
            continue
        replaced += 1
        text, passage = found
        if text in used:
            continue
        used.add(text)
        where = passage.file_name + (f", page {passage.page}" if passage.page is not None else "")
        quote = f"{intro} “{text}” ({where})\n"
        if sentence.lstrip().startswith("|"):          # a quote cannot stand inside a table: it follows the answer
            after_table.append(quote)
            continue
        if out and not out[-1].endswith("\n"):
            out[-1] = out[-1].rstrip() + "\n"
        out.append(quote)
    result = "".join(out).strip()
    if after_table:
        result = (result + "\n\n" + "".join(after_table)).strip()
    return result or not_found, replaced, removed


def labels(bad: list[numbers.Value]) -> list[str]:
    return list(dict.fromkeys(v.label() for v in bad))


@dataclass
class Outcome:
    text: str                       # the final answer
    changed: bool                   # it differs from what was streamed
    record: dict | None             # None: the check did not fire


def settle(answer: str, sources: Sources, wanted: str, not_found: str,
           regenerate: Callable[[list[str]], str | None], log: Log) -> Outcome:
    """The finished answer, made safe: kept, written once more, or repaired from the source sentences."""
    bad = bad_sentences(answer, sources)
    if not bad:
        return Outcome(answer, False, None)
    values = labels([v for _, found in bad for v in found])
    record = {"unsupported": values, "sentences": [s.strip() for s, _ in bad], "first_answer": answer}
    log(f"[chat] NUMBER MISMATCH: {', '.join(values)} - not in the sources. In: {' | '.join(record['sentences'])}")
    log("[chat] NUMBER MISMATCH: writing the answer once more with a strict instruction")
    again = regenerate(values)
    if again is not None and not language.mismatch(wanted, again):
        second = bad_sentences(again, sources)
        if not second:
            log("[chat] NUMBER MISMATCH: the second answer is supported by the sources: it is used")
            return Outcome(again, True, {**record, "action": REGENERATED})
        record["second_unsupported"] = labels([v for _, found in second for v in found])
        log(f"[chat] NUMBER MISMATCH: the second answer has unsupported values too: {', '.join(record['second_unsupported'])}")
        answer = again
    text, replaced, removed = repair(answer, sources, wanted, not_found)
    log(f"[chat] NUMBER MISMATCH: {replaced} sentence(s) replaced by the source sentence, {removed} removed")
    return Outcome(text, True, {**record, "action": REPLACED, "replaced": replaced, "removed": removed})
