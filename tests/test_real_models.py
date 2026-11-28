"""Tests with the REAL Ollama models. Skipped unless you run:   python -m pytest backend/tests --real-models

They need Ollama running with the models of backend/.env (EMBED_MODEL, CHAT_MODEL). They are slow on a CPU
(a thinking model can take minutes), so they are not part of the normal run.
"""
from __future__ import annotations

import pytest

from backend.core import embeddings
from backend.core.config import settings

pytestmark = pytest.mark.real_models


def test_the_real_embedding_model_gives_1024_numbers_and_similar_texts_are_close():
    a, b, c = embeddings.embed_texts(["Hot work needs a permit.", "A permit is required for hot work.", "Chocolate cake recipe."])
    assert len(a) == 1024
    cosine = lambda x, y: sum(p * q for p, q in zip(x, y)) / (sum(p * p for p in x) ** .5 * sum(q * q for q in y) ** .5)
    assert cosine(a, b) > cosine(a, c)


def test_the_real_chat_model_translates_an_urdu_question_for_the_search():
    from backend.features.chat import translate
    result = translate.prepare("چپٹر 4 کے title کیا ہے؟")
    assert result.english_query and "chapter" in result.english_query.lower() and "4" in result.english_query


def test_the_real_chat_model_answers_from_a_document(index_text):
    from backend.features.chat import answer
    index_text("rules.txt", "Corrective action for the near miss: always strap pallets before lifting. " * 2)
    events = list(answer.stream_answer("What is the corrective action for the near miss?", []))
    assert events[-1]["type"] == "done"
    assert "strap" in "".join(e.get("text", "") for e in events if e["type"] in ("token", "final_answer")).lower()
    assert settings.chat_model
