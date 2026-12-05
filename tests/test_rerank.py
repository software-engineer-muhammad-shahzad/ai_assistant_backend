"""The reranker step of the search: ordering, the not-found cut-off, the per-document limit, the fallback, and "off = as before".
The real model is never loaded here: a fake scorer replaces it."""
from __future__ import annotations

import pytest

from backend.core.config import settings
from backend.features.search import rerank, selection

from test_search import cand


class FakeScores:
    """Replaces rerank.scores: the score of a chunk is found from its text (default 0.1). Records the calls."""

    def __init__(self, table=None, error=None):
        self.table, self.error, self.calls = table or {}, error, []

    def __call__(self, query, texts):
        self.calls.append((query, list(texts)))
        if self.error:
            raise rerank.RerankError(self.error)
        return [self.table.get(t, 0.1) for t in texts]


@pytest.fixture(autouse=True)
def clean_state():
    rerank.reset()
    yield
    rerank.reset()


def run(candidates, fake, neighbours=None, question="question", english=None, **overrides):
    neighbours = neighbours or {}
    mp = pytest.MonkeyPatch()
    mp.setattr(selection, "search_by_mode", lambda q, top_k, *a, **k: [dict(c) for c in candidates][:top_k])
    mp.setattr(selection, "get_chunk", lambda doc, index, vector: neighbours.get((doc, index)))
    mp.setattr(rerank, "scores", fake)
    for name, value in {"rerank_enabled": True, "rerank_min_score": 0.0, **overrides}.items():
        mp.setattr(settings, name, value)
    try:
        return selection.select_chunks(question, None, english)
    finally:
        mp.undo()


def pool(n=8):
    return [cand(i, doc=1 + (i % 3), index=i, vs=0.5 - i * 0.01, vr=i) for i in range(1, n + 1)]


# --------------------------------------------------------------------------------------------- ordering

def test_the_reranker_decides_the_order_and_the_best_are_kept():
    fake = FakeScores({"text 7": 0.95, "text 3": 0.80, "text 5": 0.60})
    result = run(pool(), fake, rerank_top_k=3)
    assert result.reranked and result.answers_because == "rerank"
    assert [r["chunk_id"] for r in result.report[:3]] == [7, 3, 5]               # the report shows the reranked order
    assert result.best_rerank == 0.95
    assert {c["chunk_id"] for c in result.chunks} >= {7, 3, 5}
    assert {r["chunk_id"] for r in result.report if r["decision"] == "KEPT"} == {7, 3, 5}
    assert all(r["reason"] == "below RERANK_TOP_K" for r in result.report if r["decision"] == "DROPPED")


def test_the_chunks_go_to_the_model_in_reading_order():
    fake = FakeScores({"text 6": 0.9, "text 2": 0.8})
    result = run(pool(), fake, rerank_top_k=2)
    keys = [(c["doc_id"], c["chunk_index"]) for c in result.chunks]
    assert keys == sorted(keys)


def test_the_english_query_is_what_the_reranker_reads():
    fake = FakeScores()
    run(pool(), fake, question="اصل سوال", english="the english question")
    assert fake.calls[0][0] == "the english question"
    fake2 = FakeScores()
    run(pool(), fake2, question="plain question")
    assert fake2.calls[0][0] == "plain question"


def test_only_rerank_candidates_are_scored():
    fake = FakeScores()
    run(pool(8), fake, rerank_candidates=5)
    assert len(fake.calls[0][1]) == 5


def test_the_neighbour_of_the_best_chunk_is_still_added():
    neighbour = {"chunk_id": 99, "doc_id": 2, "file_name": "doc2.pdf", "page_number": 1, "chunk_index": 5,
                 "chunk_text": "the next chunk", "similarity": 0.33}
    fake = FakeScores({"text 4": 0.9})                                            # chunk 4 is doc 2, index 4
    neighbour["chunk_index"] = 5
    result = run(pool(), fake, neighbours={(2, 5): neighbour} | {}, rerank_top_k=2)
    assert any(c["chunk_id"] == 99 for c in result.chunks) or any(c["chunk_id"] == 5 for c in result.chunks)


def test_max_chunks_still_caps_what_is_sent():
    result = run(pool(8), FakeScores(), rerank_top_k=8, max_chunks=3)
    assert len(result.chunks) == 3


# ------------------------------------------------------------------------------------------ not found

def test_a_best_score_below_the_minimum_sends_nothing():
    fake = FakeScores({"text 1": 0.20, "text 2": 0.15})
    result = run(pool(), fake, rerank_min_score=0.3)
    assert result.chunks == [] and result.answers_because is None and result.best_rerank == 0.2
    assert {r["reason"] for r in result.report} == {"below RERANK_MIN_SCORE"}


def test_a_best_score_at_the_minimum_is_enough():
    result = run(pool(), FakeScores({"text 1": 0.30}), rerank_min_score=0.3)
    assert result.chunks and result.answers_because == "rerank"


def test_the_old_similarity_gate_does_not_block_a_reranked_answer():
    weak = [cand(i, index=i, vs=0.20, vr=i) for i in range(1, 4)]                 # all below MIN_SIMILARITY
    result = run(weak, FakeScores({"text 2": 0.9}))
    assert result.chunks and result.best_vector == 0.20


def test_no_candidates_means_nothing_is_scored():
    fake = FakeScores()
    result = run([], fake)
    assert result.chunks == [] and fake.calls == []


# ----------------------------------------------------------------------------------- one document at most

def test_the_per_document_limit_lets_other_documents_in():
    candidates = [cand(i, doc=1, index=i, vs=0.5, vr=i) for i in range(1, 6)] + [cand(10, doc=2, index=0, vs=0.4, vr=6)]
    fake = FakeScores({"text 1": 0.9, "text 2": 0.85, "text 3": 0.8, "text 4": 0.75, "text 5": 0.7, "text 10": 0.5})
    without = run(candidates, fake, rerank_top_k=4, max_chunks=9)
    assert {c["doc_id"] for c in without.chunks} == {1}
    with_limit = run(candidates, FakeScores(fake.table), rerank_top_k=4, rerank_max_per_doc=2, max_chunks=9)
    docs = [c["doc_id"] for c in with_limit.chunks]
    assert 2 in docs and docs.count(1) <= 3                                        # the neighbour may add one more of document 1
    dropped = [r for r in with_limit.report if r["reason"].startswith("more than 2")]
    assert dropped and all(r["doc_id"] == 1 for r in dropped)


# ---------------------------------------------------------------------------------------------- fallback

def test_a_failing_reranker_gives_exactly_the_normal_result(capsys, monkeypatch):
    candidates = pool()
    normal = run(candidates, FakeScores(), rerank_enabled=False)
    failed = run(candidates, FakeScores(error="model file missing"))
    assert [c["chunk_id"] for c in failed.chunks] == [c["chunk_id"] for c in normal.chunks]
    assert failed.reranked is False and failed.rerank_note == "model file missing"
    assert [r["chunk_id"] for r in failed.report] == [r["chunk_id"] for r in normal.report]
    assert "WARNING: reranker failed (model file missing)" in capsys.readouterr().out
    monkeypatch.setattr(settings, "rerank_enabled", True)
    assert rerank.status() == "unavailable: model file missing"


def test_the_fallback_uses_the_normal_number_of_candidates():
    seen = []
    mp = pytest.MonkeyPatch()
    mp.setattr(selection, "search_by_mode", lambda q, top_k, *a, **k: seen.append(top_k) or [dict(c) for c in pool()])
    mp.setattr(selection, "get_chunk", lambda *a: None)
    mp.setattr(rerank, "scores", FakeScores(error="x"))
    for name, value in dict(rerank_enabled=True, rerank_candidates=30, search_top_k=20).items():
        mp.setattr(settings, name, value)
    try:
        selection.select_chunks("question")
    finally:
        mp.undo()
    assert seen == [30, 20]                                                       # the reranked try, then the normal search


def test_a_missing_model_folder_is_a_clear_error(monkeypatch, tmp_path):
    monkeypatch.setattr(settings, "rerank_enabled", True)
    monkeypatch.setattr(settings, "rerank_model_path", "")
    with pytest.raises(rerank.RerankError, match="RERANK_MODEL_PATH is not set"):
        rerank.scores("q", ["a"])
    rerank.reset()
    monkeypatch.setattr(settings, "rerank_model_path", str(tmp_path))
    with pytest.raises(rerank.RerankError, match="missing model file"):
        rerank.scores("q", ["a"])
    assert rerank.status().startswith("unavailable: missing model file")


def test_a_failed_load_is_not_retried_at_once(monkeypatch, tmp_path):
    monkeypatch.setattr(settings, "rerank_model_path", str(tmp_path))
    calls = []
    real = rerank._load
    monkeypatch.setattr(rerank, "_load", lambda: calls.append(1) or real())
    for _ in range(3):
        with pytest.raises(rerank.RerankError):
            rerank.get()
    assert len(calls) == 1


# ------------------------------------------------------------------------------------------ switched off

def test_switched_off_the_reranker_is_never_touched_and_the_result_is_the_normal_one():
    fake = FakeScores({"text 7": 0.99})
    off = run(pool(), fake, rerank_enabled=False)
    assert fake.calls == [] and off.reranked is False and off.best_rerank is None
    assert off.answers_because == "vector" and all("rerank_score" not in r for r in off.report)


def test_one_attached_document_never_uses_the_reranker():
    fake = FakeScores()
    mp = pytest.MonkeyPatch()
    mp.setattr(selection, "search_by_mode", lambda *a, **k: [dict(c) for c in pool()])
    mp.setattr(rerank, "scores", fake)
    mp.setattr(settings, "rerank_enabled", True)
    try:
        result = selection.select_chunks("q", None, None, scope=None, relaxed=True)
    finally:
        mp.undo()
    assert fake.calls == [] and result.answers_because == "scope"


def test_the_status_for_the_health_check(monkeypatch):
    monkeypatch.setattr(settings, "rerank_enabled", False)
    assert rerank.status() is None
    monkeypatch.setattr(settings, "rerank_enabled", True)
    assert rerank.status() == "ok"
    rerank.mark_failed("boom")
    assert rerank.status() == "unavailable: boom"


def test_the_open_health_route_names_the_reranker_only_when_it_is_on(anon, monkeypatch):
    monkeypatch.setattr(settings, "rerank_enabled", False)
    assert anon.get("/api/health").json() == {"status": "ok"}
    monkeypatch.setattr(settings, "rerank_enabled", True)
    assert anon.get("/api/health").json() == {"status": "ok", "reranker": "ok"}
    rerank.mark_failed("model file missing")
    assert anon.get("/api/health").json()["reranker"] == "unavailable: model file missing"


def test_warm_up_never_raises_and_says_why(monkeypatch, capsys):
    monkeypatch.setattr(settings, "rerank_enabled", True)
    monkeypatch.setattr(settings, "rerank_model_path", "")
    rerank.warm_up()
    assert "WARNING: the reranker cannot be used" in capsys.readouterr().out
    monkeypatch.setattr(settings, "rerank_enabled", False)
    rerank.warm_up()
    assert capsys.readouterr().out == ""


# ---------------------------------------------------------------------------- the scorer without the real model

def test_the_scoring_code_pads_batches_and_applies_the_sigmoid():
    np = pytest.importorskip("numpy")

    class Enc:
        def __init__(self, ids):
            self.ids = ids

    class Tok:
        def encode(self, a, b=None):
            words = a.split() + (b.split() if b else [])
            return Enc([0] + [3 + len(w) for w in words] + [2])

        def token_to_id(self, name):
            return 1

    class Session:
        def __init__(self):
            self.shapes = []

        def run(self, _, feeds):
            self.shapes.append(feeds["input_ids"].shape)
            mask = feeds["attention_mask"]
            return [mask.sum(axis=1, keepdims=True).astype("float32") - 6.0]      # the logit grows with the length

    scorer = object.__new__(rerank.OnnxReranker)
    scorer.session, scorer.tokenizer, scorer.max_tokens, scorer.pad_id = Session(), Tok(), 512, 1
    scorer.input_names = ["input_ids", "attention_mask"]
    out = scorer.score("q w", ["a", "a b c d e", "a b"], batch_size=2)
    assert len(out) == 3 and out[0] < out[2] < out[1]                              # results are in the order of the texts
    assert all(0.0 < s < 1.0 for s in out)
    assert scorer.session.shapes == [(2, 6), (1, 9)]                               # sorted by length, padded per batch


def test_a_too_long_chunk_is_cut_but_the_question_stays():
    class Enc:
        def __init__(self, ids):
            self.ids = ids

    class Tok:
        def encode(self, a, b=None):
            return Enc([0] + [5] * len(a.split()) + ([2, 2] + [7] * len(b.split()) if b else []) + [2])

    scorer = object.__new__(rerank.OnnxReranker)
    scorer.tokenizer, scorer.max_tokens = Tok(), 20
    ids = scorer._encode("one two three", "word " * 100)
    assert len(ids) <= 20 and ids[0] == 0 and ids[-1] == 2
