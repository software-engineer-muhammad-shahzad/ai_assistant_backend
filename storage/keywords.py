"""Words of a question for the keyword search. No SQL, no database: every storage backend uses this.

The Oracle backend turns the words into an Oracle Text query, a PostgreSQL backend would turn the same
words into a to_tsquery() string.
"""
from __future__ import annotations

import unicodedata

MAX_QUERY_TERMS = 24  # a very long question must not build a huge keyword query

# Very common English words. They carry no meaning for a keyword search.
STOP_WORDS = frozenset("""
a about above after again against all also am an and any are as at be because been
before being below between both but by can cannot could did do does doing down during
each few for from further had has have having he her here hers him his how i if in
into is it its just me more most my no nor not now of off on once only or other our
out over own same she should so some such than that the their them then there these
they this those through to too under until up very was we were what when where which
while who whom why will with would you your
tell please give list show explain describe many much
""".split())


def search_terms(text: str) -> list[str]:
    """Lowercase words made of letters, digits and hyphens (Urdu letters included).
    Stop words and one-letter words are removed. Acronyms (LEL, LOTO, PTW, H2S) stay."""
    chars = []
    for ch in text.lower():
        keep = ch.isalnum() or ch == "-" or unicodedata.category(ch).startswith("M")  # M = marks
        chars.append(ch if keep else " ")
    terms: list[str] = []
    for word in "".join(chars).split():
        word = word.strip("-")
        if len(word) >= 2 and word not in STOP_WORDS and any(c.isalnum() for c in word):
            if word not in terms:
                terms.append(word)
    return terms[:MAX_QUERY_TERMS]
