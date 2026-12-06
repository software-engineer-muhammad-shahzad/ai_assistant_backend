"""Suggested follow-up questions, written by the SAME chat model in the SAME call as the answer.

The model is asked to end its answer with

    <followups>
    question 1
    question 2
    question 3
    </followups>

A small model does not always do that. It may forget the closing tag, use a heading
("You might also ask:") or just write the questions as plain lines. Suggestions must NEVER stay inside
the answer text, so after the answer is complete finalize() looks for them in this order:

  a) a proper <followups>...</followups> block
  b) an opening tag without a closing tag (the lines after it)
  c) a heading such as "Follow-up questions:" / "You might also ask:" followed by lines
  d) fallback: the answer ENDS with 2 to 4 lines that each end with "?", and there is text before them

In every case the questions are removed from the answer text, numbering and bullets are stripped,
duplicates and repeats of the user's question are dropped, and at most FOLLOWUP_SUGGESTIONS are kept.

While the answer streams, BlockFilter hides the tagged block (a, b). Questions written as plain lines (c, d)
can only be recognised at the end, so the backend then sends the cleaned text as a "final_answer" event.

Nothing here can fail an answer: no suggestions are found -> the answer is shown as it is.
"""
from __future__ import annotations

import re

from backend.core.config import settings

TAGS = ("<followups>", "</followups>")
_ANY = re.compile(r"<\s*/?\s*followups\s*>", re.I)   # opening, or a stray closing tag
_CLOSE = re.compile(r"<\s*/\s*followups\s*>", re.I)

NEAR_DUPLICATE = 0.5    # word overlap from which a new suggestion counts as a repeat of one already shown
MAX_WORDS = 12          # asked of the model, per question
ACCEPT_WORDS = 18       # a small model often writes 13-16 words; only longer ones are dropped
MAX_CHARS = 160
_BULLET = re.compile(r"^\s*(?:[-*•●>#]+|\(?\d+[.):\-]|[a-z][.)])\s*", re.I)
_PLACEHOLDER = re.compile(r"^(?:the\s+)?(?:question|follow-?up|suggestion)\s*(?:#|no\.?)?\s*\d*\s*[:.]?$", re.I)
_HEADING = re.compile(
    r"^\W*(?:follow[\s-]?up\s+questions?|you\s+might\s+also\s+ask|you\s+may\s+also\s+ask"
    r"|suggested\s+(?:follow[\s-]?up\s+)?questions?|related\s+questions?|other\s+questions?)\W*$",
    re.I,
)
_LEAD_IN = re.compile(r"question|ask|follow", re.I)
_NOT_FOUND = "could not find"
_NOT_FOUND_UR = ("ذکر نہیں ہے", "جواب نہیں ملا")      # the Urdu "not found" sentences (features/chat/scopes.py)
_QUESTION_MARKS = ("?", "؟")        # English and Urdu question marks

# The example in the prompt. A small model sometimes copies it, so these are never suggested.
EXAMPLE_TEXT = "Ladders must be inspected before every use."
EXAMPLE_QUESTIONS = (
    "[first question about the context]",
    "[second question about the context]",
    "[third question about the context]",
)


def enabled() -> bool:
    return settings.followup_suggestions > 0


def instruction() -> str:
    """The format instruction for the system prompt (empty when the feature is off)."""
    n = settings.followup_suggestions
    if n <= 0:
        return ""
    example = "\n".join(EXAMPLE_QUESTIONS[:n])
    return (
        "\n\nAfter your answer, end with a block in exactly this format and write nothing after it:\n"
        f"<followups>\n{example}\n</followups>\n"
        f"Replace each [bracketed] line with a real question of your own ({n} in total). Rules for the questions:\n"
        f"- Short: at most {MAX_WORDS} words each.\n"
        "- In the same language as the user's question.\n"
        "- Related to the topic of the user's question.\n"
        "- ONLY about information that is written in the provided context (including parts of the "
        "context you did not use in your answer), so the documents can answer each one.\n"
        "- Do not repeat or rephrase the user's question, and do not repeat each other.\n"
        "- Never write the questions as normal text. They go only inside the <followups> tags.\n"
        "- If you could not find the answer in the context, do not write the block at all.\n"
        f"Example of a complete reply:\n{EXAMPLE_TEXT}\n\n<followups>\n{example}\n</followups>"
    )


def reminder() -> str:
    """The very last line of the prompt (a small model follows the last words best)."""
    n = settings.followup_suggestions
    if n <= 0:
        return ""
    return (f"\n\nEnd with the <followups> block in exactly the required format "
            f"({n} questions, one per line, then </followups>).")


# ------------------------------------------------------------------ streaming: hide the tagged block

def _tail_overlap(text: str) -> int:
    """Length of the longest ending of `text` that could be the start of a tag (e.g. '<follow')."""
    low = text.lower()
    for size in range(min(len(TAGS[1]) - 1, len(low)), 0, -1):
        if any(tag.startswith(low[-size:]) for tag in TAGS):
            return size
    return 0


class BlockFilter:
    """Feed the answer in pieces; get back only the part that may be shown.

    Text that could be the start of the tag is held back until the next piece shows whether it is.
    Once the tag appears, everything after it is the (hidden) block."""

    def __init__(self) -> None:
        self._held = ""          # shown text not yet released (trailing spaces / a partial tag)
        self._block: str | None = None   # None until the tag was seen
        self._stray = False              # the block began with a closing tag (the model got it backwards)
        self._shown: list[str] = []

    @property
    def text(self) -> str:
        """The visible answer so far (without the block)."""
        return "".join(self._shown)

    @property
    def block(self) -> str | None:
        """The hidden text after the tag (None: the model wrote no tag)."""
        return None if self._stray else self._block

    def feed(self, piece: str) -> str:
        if self._block is not None:
            self._block += piece
            return ""
        buf = self._held + piece
        found = _ANY.search(buf)
        if found:
            self._stray = "/" in found.group()
            self._block = buf[found.end():]
            out = buf[:found.start()].rstrip()
            self._held = ""
        else:
            keep = _tail_overlap(buf)
            body = buf[: len(buf) - keep] if keep else buf
            out = body.rstrip()
            self._held = buf[len(out):]
        if out:
            self._shown.append(out)
        return out

    def finish(self) -> str:
        """The answer is complete. Returns text still held back (a partial tag that was not one)."""
        out = ""
        if self._block is None and self._held.strip():
            out = self._held.rstrip()
            self._shown.append(out)
        self._held = ""
        return out


# ------------------------------------------------------------------ cleaning the questions

def _words(text: str) -> set[str]:
    """The words of a text, a plural "s" dropped (acid / acids are the same word)."""
    return {w[:-1] if len(w) > 3 and w.endswith("s") else w for w in re.findall(r"\w+", text.lower())}


def _too_similar(a: str, b: str, threshold: float = 0.8) -> bool:
    wa, wb = _words(a), _words(b)
    if not wa or not wb:
        return False
    return len(wa & wb) / len(wa | wb) >= threshold


def _plain(line: str) -> str:
    """One line without bullet / number and without quotes or emphasis marks."""
    return _BULLET.sub("", line).strip().strip("\"'`*_“”‘’ ")


def clean_suggestions(lines: list[str], avoid: list[str], limit: int) -> list[str]:
    """Questions from model lines: no numbering, no placeholders, not too long, not copied from the prompt example, and none
    that repeats (or nearly repeats) one of `avoid` or an earlier kept question. At most `limit`."""
    questions: list[str] = []
    for raw in lines:
        q = _plain(raw)
        if not q or _PLACEHOLDER.match(q):
            continue
        if len(q) > MAX_CHARS or len(q.split()) > ACCEPT_WORDS:
            continue
        if any(q.lower() == e.lower() for e in EXAMPLE_QUESTIONS):
            continue                            # copied from the example in the prompt
        if any(_too_similar(q, old, NEAR_DUPLICATE) for old in avoid) or any(_too_similar(q, kept) for kept in questions):
            continue
        questions.append(q)
        if len(questions) >= limit:
            break
    return questions


def _clean_questions(lines: list[str], user_question: str) -> list[str]:
    return clean_suggestions(lines, [user_question], settings.followup_suggestions or 5)    # (5: old answers are cleaned even when the feature is off)


def parse(block: str, user_question: str = "") -> list[str]:
    """Questions from the text after <followups>, up to </followups>. The small model often forgets
    the closing tag; the answer finished normally, so the lines up to the end are used."""
    closed = _CLOSE.search(block)
    body = block[: closed.start()] if closed else block
    return _clean_questions(body.splitlines(), user_question)


def _is_question(line: str) -> bool:
    return _plain(line).endswith(_QUESTION_MARKS)


def extract_plain(text: str, user_question: str = "") -> tuple[str, list[str]]:
    """Cases c) and d): suggestions written as normal text at the end of the answer.
    Returns (the answer without them, the questions). Text without them is returned unchanged."""
    lines = text.rstrip().split("\n")

    # c) a heading, then only question lines
    for i in range(len(lines) - 1, -1, -1):
        if lines[i].strip() and _HEADING.match(lines[i]):
            tail = [l for l in lines[i + 1:] if l.strip()]
            head = "\n".join(lines[:i]).rstrip()
            if head and 1 <= len(tail) <= 6 and all(_is_question(l) for l in tail):
                return head, _clean_questions(tail, user_question)
            break

    # d) the answer ends with 2-4 question lines and there is a normal sentence before them
    asked: list[int] = []
    j = len(lines) - 1
    while j >= 0:
        if not lines[j].strip():
            j -= 1
        elif _is_question(lines[j]):
            asked.append(j)
            j -= 1
        else:
            break
    if 2 <= len(asked) <= 4 and j >= 0:
        head_lines = lines[: min(asked)]
        # drop a lead-in such as "Here are some questions you could ask:"
        while head_lines and not head_lines[-1].strip():
            head_lines.pop()
        if len(head_lines) > 1 and head_lines[-1].rstrip().endswith(":") and _LEAD_IN.search(head_lines[-1]):
            head_lines.pop()
        head = "\n".join(head_lines).rstrip()
        if head:
            return head, _clean_questions([lines[k] for k in sorted(asked)], user_question)
    return text, []


def finalize(block: BlockFilter, user_question: str = "") -> tuple[str, list[str]]:
    """The answer is complete: (the answer text without any suggestions, the suggestions). Never raises."""
    shown = block.text
    try:
        questions = parse(block.block, user_question) if block.block is not None else []   # a) and b)
        clean, plain = extract_plain(shown, user_question)                                 # c) and d)
        if not questions:
            questions = plain
        if _NOT_FOUND in clean.lower() or any(p in clean for p in _NOT_FOUND_UR):
            questions = []                      # a "not found" answer gets no suggestions
        return clean, questions
    except Exception:
        return shown, []


def not_found_answer(text: str) -> bool:
    """True for a "not found" answer (English or Urdu): it gets no suggestions."""
    return _NOT_FOUND in text.lower() or any(p in text for p in _NOT_FOUND_UR) or "do not mention" in text.lower()         or "does not mention" in text.lower()


def clean_message(text: str) -> str:
    """An old answer for the conversation history: never contains suggestions (the model would copy them)."""
    found = _ANY.search(text)
    text = text[: found.start()].rstrip() if found else text
    if enabled():
        text = extract_plain(text)[0]
    return text
