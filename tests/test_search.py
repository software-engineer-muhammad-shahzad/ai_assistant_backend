"""Search: vector, keyword, hybrid (RRF), who may see what, and the rules that choose the chunks."""
from __future__ import annotations

from datetime import timedelta

import pytest

from array import array

from backend.core.config import settings
from backend.core.timeutil import utcnow
from backend.features.search import search as search_mod
from backend.features.search import selection
from backend.features.search.search import build_text_query, get_chunk, keyword_search, search_by_mode, search_chunks
from backend.storage import keywords

from fakes import text_vector

LADDERS = "Ladders must be inspected before every use. Damaged ladders are reported to the supervisor."
EXTINGUISHER = "Fire extinguishers are inspected every month. The extinguisher log records the inspection date."
TORQUE = "The probe wrench torque is seventeen newton metres."
URDU = "حفاظتی ہیلمٹ ہر وقت پہننا ضروری ہے۔"


@pytest.fixture
def corpus(index_text):
    for name, text in (("ladders.txt", LADDERS), ("extinguisher.txt", EXTINGUISHER), ("torque.txt", TORQUE), ("urdu.txt", URDU)):
        assert index_text(name, text).status == "INDEXED"


def oracle_sql(statement):
    from backend.storage.oracle.connection import get_connection
    with get_connection() as conn:
        conn.cursor().execute(statement)
        conn.commit()


# ------------------------------------------------------------------ keyword query building

@pytest.mark.parametrize("question,expected", [
    ("What are the source of NOISE?", ["source", "noise"]),
    ("LEL limit for H2S in confined-space", ["lel", "limit", "h2s", "confined-space"]),
    ("fire fire FIRE", ["fire"]),                                  # no duplicates
    ("a b c", []),                                                 # one-letter words and stop words
    ("the of and", []),
    ("چپٹر 4 کے title کیا ہے؟", ["چپٹر", "کے", "title", "کیا", "ہے"]),    # Urdu letters are kept
    ("Form F-12, PTW? (urgent!)", ["form", "f-12", "ptw", "urgent"]),
])
def test_search_terms(question, expected):
    assert keywords.search_terms(question) == expected


def test_search_terms_are_limited():
    assert len(keywords.search_terms(" ".join(f"word{i}" for i in range(100)))) == keywords.MAX_QUERY_TERMS == 24


@pytest.mark.oracle26ai
def test_the_keyword_query_cannot_be_broken_by_the_question():
    assert build_text_query("what are the source of noise?") == "{source} ACCUM {noise}"
    assert build_text_query("the of and") is None
    query = build_text_query("what is NEAR AND OR WITHIN ( ) $ ? alarm")
    assert query == "{near} ACCUM {within} ACCUM {alarm}"            # every word in braces: operators are plain text


# ------------------------------------------------------------------ vector search

def test_vector_search_returns_the_closest_chunk_first(corpus):
    results = search_by_mode("ladders inspected before use", 10, "vector")
    assert results[0]["file_name"] == "ladders.txt" and results[0]["vector_rank"] == 1
    sims = [r["vector_similarity"] for r in results]
    assert sims == sorted(sims, reverse=True) and results[0]["keyword_score"] is None
    expected = round(sum(a * b for a, b in zip(text_vector("ladders inspected before use"), text_vector(LADDERS))), 3)
    assert results[0]["vector_similarity"] == pytest.approx(expected, abs=0.002)        # similarity = 1 - cosine distance


def test_vector_search_respects_top_k_and_validates(corpus):
    assert len(search_chunks("ladders", 2)) == 2
    with pytest.raises(ValueError, match="empty"):
        search_chunks("   ")
    with pytest.raises(ValueError, match="top_k"):
        search_chunks("ladders", top_k=0)
    row = search_chunks("ladders", 1)[0]
    assert set(row) >= {"chunk_id", "doc_id", "file_name", "page_number", "chunk_index", "chunk_text", "similarity"}


def test_a_ready_query_vector_is_not_embedded_again(corpus, fake_embed):
    vector = array("f", text_vector("ladders"))
    before = len(fake_embed.calls)
    search_chunks("ladders", 3, query_vector=vector)
    assert len(fake_embed.calls) == before


# ------------------------------------------------------------------ keyword search

def test_keyword_search_finds_exact_words_and_scores_them(corpus):
    results = search_by_mode("extinguisher log", 10, "keyword")
    assert [r["file_name"] for r in results][0] == "extinguisher.txt"
    top = results[0]
    assert top["keyword_rank"] == 1 and 0 < top["keyword_score"] <= 100 and top["vector_rank"] is None
    assert top["vector_similarity"] > 0                                       # keyword hits still get a vector similarity
    assert search_by_mode("zzzunknownword", 5, "keyword") == []


def test_keyword_search_handles_urdu_acronyms_and_odd_characters(corpus, index_text):
    assert search_by_mode("ہیلمٹ", 5, "keyword")[0]["file_name"] == "urdu.txt"
    index_text("codes.txt", "The LEL limit is ten percent and form F-12 must be signed.")
    assert search_by_mode("what is the LEL limit?", 5, "keyword")[0]["file_name"] == "codes.txt"
    assert search_by_mode("what is NEAR AND OR ABOUT ( ) $ ? ! ladders", 5, "keyword")      # does not raise
    assert keyword_search("the of and", 5) == []                                            # nothing to search for


@pytest.mark.oracle26ai
def test_when_the_text_index_is_missing_the_vector_search_still_works(corpus):
    oracle_sql("DROP INDEX pt_idx_chunks_text")
    try:
        assert keyword_search("ladders", 5) == []                                           # logged, not raised
        hybrid = search_by_mode("ladders inspected", 5, "hybrid")
        assert hybrid and hybrid[0]["file_name"] == "ladders.txt" and hybrid[0]["keyword_rank"] is None
    finally:
        from schema import TEXT_INDEX
        oracle_sql(TEXT_INDEX)


# ------------------------------------------------------------------ hybrid

def test_hybrid_merges_both_searches_with_rank_fusion(corpus):
    timings = {}
    results = search_by_mode("ladders inspected", 10, "hybrid", timings=timings)
    top = results[0]
    assert top["file_name"] == "ladders.txt" and top["vector_rank"] == 1 and top["keyword_rank"] == 1
    assert top["rrf_score"] == pytest.approx(2 / (settings.rrf_k + 1), abs=1e-6)             # found by both, first in both
    scores = [r["rrf_score"] for r in results]
    assert scores == sorted(scores, reverse=True)
    assert len({r["chunk_id"] for r in results}) == len(results)                            # one candidate per chunk
    assert {"embed", "vector", "keyword", "merge"} <= set(timings)


def test_a_chunk_found_only_by_keyword_gets_a_vector_similarity(corpus):
    only_keyword = [r for r in search_by_mode("extinguisher", 1, "hybrid") if r["vector_rank"] is None and r["keyword_rank"]]
    for r in only_keyword:
        assert r["vector_similarity"] is not None


def test_search_by_mode_validation(corpus):
    with pytest.raises(ValueError, match="mode"):
        search_by_mode("ladders", 5, "nonsense")
    with pytest.raises(ValueError, match="empty"):
        search_by_mode("  ", 5)
    assert search_by_mode("ladders", 5)[0]["file_name"] == "ladders.txt"                     # default mode = SEARCH_MODE


def test_a_neighbour_chunk_can_be_fetched_by_position(index_text):
    text = "\n\n".join(f"Section {i} describes topic{i}. " + f"detail{i} " * 120 for i in range(6))
    assert index_text("long.txt", text).chunks >= 3
    first = search_by_mode("topic1 detail1", 5, "vector")[0]
    neighbour = get_chunk(first["doc_id"], first["chunk_index"] + 1, array("f", text_vector("topic2")))
    assert neighbour["chunk_index"] == first["chunk_index"] + 1 and neighbour["file_name"] == "long.txt"
    assert get_chunk(first["doc_id"], 9999, array("f", text_vector("x"))) is None
    ids = [first["chunk_id"], neighbour["chunk_id"]]
    sims = storage_chunks().similarities(ids, array("f", text_vector("topic1 detail1")))
    assert set(sims) == set(ids) and sims[first["chunk_id"]] > sims[neighbour["chunk_id"]]


def storage_chunks():
    from backend.storage import storage
    return storage().chunks


# ------------------------------------------------------------------ who may see what

def test_knowledge_is_for_everyone_and_user_files_only_for_their_owner(index_text):
    index_text("kb.txt", "Scaffolding must be erected by trained staff. " * 3)
    index_text("mine.txt", "My private scaffolding checklist for the warehouse. " * 3, owner="e1001")
    found = lambda owner: {r["file_name"] for r in search_by_mode("scaffolding", 10, "hybrid", owner)}
    assert found(None) == {"kb.txt"}
    assert found("e1002") == {"kb.txt"}
    assert found("e1001") == {"kb.txt", "mine.txt"}
    keyword_only = {r["file_name"] for r in search_by_mode("scaffolding", 10, "keyword", "e1002")}
    assert keyword_only == {"kb.txt"}


def test_only_ready_unexpired_documents_are_searched(index_text, db):
    index_text("ready.txt", "Welding screens protect other workers. " * 3)
    for name in ("pending.txt", "failed.txt", "expired.txt"):
        index_text(name, "Welding screens protect other workers. " * 3, owner="e1001", expires_at=utcnow() + timedelta(days=5))
    db.execute("UPDATE documents SET status = 'PENDING' WHERE file_name = 'pending.txt'")
    db.execute("UPDATE documents SET status = 'FAILED' WHERE file_name = 'failed.txt'")
    db.execute("UPDATE documents SET expires_at = %(t)s WHERE file_name = 'expired.txt'", {"t": utcnow() - timedelta(minutes=1)})
    for mode in ("vector", "keyword", "hybrid"):
        assert {r["file_name"] for r in search_by_mode("welding screens", 10, mode, "e1001")} == {"ready.txt"}, mode


# ------------------------------------------------------------------ merging the searches of an Urdu question

def cand(chunk_id, doc=1, index=0, vs=None, vr=None, ks=None, kr=None, page=1):
    return {"chunk_id": chunk_id, "doc_id": doc, "file_name": f"doc{doc}.pdf", "page_number": page, "chunk_index": index,
            "chunk_text": f"text {chunk_id}", "vector_similarity": vs, "vector_rank": vr, "keyword_score": ks,
            "keyword_rank": kr, "rrf_score": 0.0}


def test_fuse_adds_rank_scores_and_keeps_the_best_numbers():
    first = [cand(1, vs=0.30, vr=1), cand(2, vs=0.25, vr=2)]
    second = [cand(3, vs=0.62, vr=1, ks=70.0, kr=1), cand(1, vs=0.55, vr=2), cand(4, vs=0.20, ks=40.0, kr=2)]
    fused = {c["chunk_id"]: c for c in selection.fuse([first, second])}
    rrf = lambda *positions: round(sum(1 / (settings.rrf_k + p) for p in positions), 6)
    assert fused[1]["rrf_score"] == rrf(1, 2) and fused[3]["rrf_score"] == rrf(1) and fused[2]["rrf_score"] == rrf(2)
    assert fused[1]["vector_similarity"] == 0.55 and fused[1]["vector_rank"] == 1       # best across both searches
    assert fused[3]["keyword_score"] == 70.0 and fused[4]["vector_similarity"] == 0.20
    assert selection.fuse([first, second])[0]["chunk_id"] == 1                          # found by both: first
    assert selection.fuse([]) == []


# ------------------------------------------------------------------ the selection rules

def select(candidates, neighbours=None, **overrides):
    """select_chunks with the search replaced by `candidates` and the neighbour lookup by `neighbours`
    ({(doc_id, chunk_index): chunk}); settings can be overridden for the call."""
    neighbours = neighbours or {}
    mp = pytest.MonkeyPatch()
    mp.setattr(selection, "search_by_mode", lambda *a, **k: [dict(c) for c in candidates])
    mp.setattr(selection, "get_chunk", lambda doc, index, vector: neighbours.get((doc, index)))
    for name, value in overrides.items():
        mp.setattr(settings, name, value)
    try:
        return selection.select_chunks("question")
    finally:
        mp.undo()


def reasons(result):
    return {(r["doc_id"], r["chunk_index"]): (r["decision"], r["reason"]) for r in result.report}


def test_nothing_is_used_when_nothing_is_good_enough():
    result = select([cand(1, vs=0.30, vr=1), cand(2, vs=0.20, vr=2, ks=0.05, kr=1)])
    assert result.chunks == [] and result.answers_because is None and result.best_vector == 0.30
    assert {r["decision"] for r in result.report} == {"DROPPED"} and {r["reason"] for r in result.report} == {"below minimum"}
    assert select([]).chunks == [] and select([]).fetched == 0


def test_chunks_within_the_gap_of_the_best_are_kept():
    result = select([cand(1, index=0, vs=0.62, vr=1), cand(2, index=5, vs=0.58, vr=2), cand(3, index=9, vs=0.50, vr=3),
                     cand(4, index=12, vs=0.41, vr=4)])
    assert result.answers_because == "vector" and result.cutoff == pytest.approx(0.56)         # best - RELATIVE_GAP
    assert [c["chunk_index"] for c in result.chunks if not c.get("extra")][:2] == [0, 5]
    decided = reasons(result)
    assert decided[(1, 5)] == ("KEPT", "vector within gap")
    assert decided[(1, 9)] == ("DROPPED", "below gap") and decided[(1, 12)] == ("DROPPED", "below gap")


def test_the_cutoff_never_goes_below_the_minimum_similarity():
    result = select([cand(1, index=0, vs=0.43, vr=1), cand(2, index=4, vs=0.40, vr=2), cand(3, index=8, vs=0.39, vr=3)])
    assert result.cutoff == pytest.approx(0.40)                                                # max(0.43 - 0.06, MIN_SIMILARITY)
    assert reasons(result)[(1, 8)][0] == "DROPPED" and reasons(result)[(1, 4)][0] == "KEPT"


def test_exact_keywords_can_answer_when_the_vectors_are_weak():
    result = select([cand(1, index=0, vs=0.30, vr=1, ks=0.55, kr=1), cand(2, index=3, vs=0.28, vr=2, ks=0.40, kr=2),
                     cand(3, index=6, vs=0.27, vr=3, ks=0.05, kr=3)])
    assert result.answers_because == "keyword" and result.top_keyword == 0.55
    assert result.cutoff == pytest.approx(settings.min_similarity)                 # the vectors are below it: nothing is kept by vector
    kept = {k for k, (d, _) in reasons(result).items() if d == "KEPT"}
    assert kept == {(1, 0), (1, 3)}                                                           # the top KEYWORD_KEEP_TOP = 2
    assert reasons(result)[(1, 6)][0] == "DROPPED"


def test_vector_and_keyword_together():
    result = select([cand(1, vs=0.70, vr=1, ks=0.80, kr=1)])
    assert result.answers_because == "vector+keyword" and reasons(result)[(1, 0)] == ("KEPT", "vector + keyword top 2")


def test_the_next_chunk_of_the_best_result_is_added_from_the_database():
    neighbour = {"chunk_id": 99, "doc_id": 1, "file_name": "doc1.pdf", "page_number": 1, "chunk_index": 1,
                 "chunk_text": "the next chunk", "similarity": 0.33}
    result = select([cand(1, index=0, vs=0.62, vr=1)], neighbours={(1, 1): neighbour})
    assert [c["chunk_index"] for c in result.chunks] == [0, 1]
    extra = next(r for r in result.report if r["chunk_index"] == 1)
    assert extra["decision"] == "NEIGHBOUR" and extra["extra"] is True and "next chunk" in extra["reason"]
    assert result.chunks[1]["similarity"] == 0.33


def test_the_neighbour_is_not_fetched_when_it_is_a_candidate_or_already_kept(monkeypatch):
    def must_not_be_called(*args):
        raise AssertionError("the database was asked for a chunk that is already known")
    monkeypatch.setattr(selection, "get_chunk", must_not_be_called)
    weak_neighbour = [cand(1, index=0, vs=0.62, vr=1), cand(2, index=1, vs=0.20, vr=2)]        # the next chunk is a weak candidate
    monkeypatch.setattr(selection, "search_by_mode", lambda *a, **k: [dict(c) for c in weak_neighbour])
    result = selection.select_chunks("q")
    assert reasons(result)[(1, 1)] == ("NEIGHBOUR", "next chunk after the best result") and len(result.chunks) == 2
    strong = [cand(1, index=0, vs=0.62, vr=1), cand(2, index=1, vs=0.61, vr=2)]                # already kept by the gap rule
    monkeypatch.setattr(selection, "search_by_mode", lambda *a, **k: [dict(c) for c in strong])
    both = selection.select_chunks("q")
    assert reasons(both)[(1, 1)][0] == "KEPT" and len(both.chunks) == 2


def test_a_missing_or_failing_neighbour_does_not_stop_the_answer(monkeypatch):
    result = select([cand(1, index=0, vs=0.62, vr=1)])                                         # no neighbour exists
    assert [c["chunk_index"] for c in result.chunks] == [0]
    monkeypatch.setattr(selection, "search_by_mode", lambda *a, **k: [cand(1, index=0, vs=0.62, vr=1)])
    monkeypatch.setattr(selection, "get_chunk", lambda *a: (_ for _ in ()).throw(RuntimeError("db down")))
    assert [c["chunk_index"] for c in selection.select_chunks("q").chunks] == [0]


def test_at_most_max_chunks_are_used_and_the_best_and_its_neighbour_come_first():
    candidates = [cand(i, doc=i, index=0, vs=0.62 - i * 0.001, vr=i) for i in range(1, 9)]
    result = select(candidates, max_chunks=3)
    assert len(result.chunks) == 3
    over = [r for r in result.report if r["reason"] == "over MAX_CHUNKS"]
    assert len(over) == 5 and {r["chunk_id"] for r in over} == {4, 5, 6, 7, 8}               # the first three (by rank) stay
    assert select(candidates, max_chunks=0).chunks                                              # at least one chunk always remains


def test_chunks_are_sent_in_reading_order():
    result = select([cand(1, doc=2, index=7, vs=0.62, vr=1), cand(2, doc=1, index=3, vs=0.61, vr=2), cand(3, doc=2, index=2, vs=0.60, vr=3)])
    assert [(c["doc_id"], c["chunk_index"]) for c in result.chunks] == [(1, 3), (2, 2), (2, 7)]     # by document, then position


def test_an_english_query_is_searched_too_and_merged(monkeypatch, fake_embed):
    calls = []

    def fake_search(question, top_k, mode, owner, vector, timings, scope=None):
        calls.append(question)
        return [cand(1, vs=0.30, vr=1)] if question == "original" else [cand(2, vs=0.62, vr=1)]
    monkeypatch.setattr(selection, "search_by_mode", fake_search)
    monkeypatch.setattr(selection, "get_chunk", lambda *a: None)
    result = selection.select_chunks("original", None, "english words")
    assert calls == ["original", "english words"] and result.english_query == "english words"
    assert result.fetched == 2 and result.best_vector == 0.62 and "fuse" in result.timings
    assert fake_embed.embedded[-2:] == ["original", "english words"]


def test_a_failing_english_search_falls_back_to_the_original(monkeypatch):
    def fake_search(question, *a, **k):
        if question == "english words":
            raise RuntimeError("boom")
        return [cand(1, vs=0.62, vr=1)]
    monkeypatch.setattr(selection, "search_by_mode", fake_search)
    monkeypatch.setattr(selection, "get_chunk", lambda *a: None)
    assert len(selection.select_chunks("original", None, "english words").chunks) == 1


# ------------------------------------------------------------------ selection on the real (scratch) data

def test_selection_on_indexed_documents(corpus):
    result = selection.select_chunks("how often are fire extinguishers inspected")
    assert result.answers_because and result.report[0]["file_name"] == "extinguisher.txt"        # the best candidate
    assert "extinguisher.txt" in [c["file_name"] for c in result.chunks]
    assert all(c["similarity"] == c["vector_similarity"] for c in result.chunks)
    assert selection.select_chunks("completely unrelated cooking recipe").chunks == []


def test_the_neighbour_of_a_long_document_is_included(index_text):
    text = "\n\n".join(f"Section {i} describes topic{i}. " + f"detail{i} " * 120 for i in range(6))
    index_text("long.txt", text)
    result = selection.select_chunks("topic2 detail2 detail2 detail2")
    indexes = [c["chunk_index"] for c in result.chunks]
    best = next(r for r in result.report if r["decision"] == "KEPT")["chunk_index"]
    assert best + 1 in indexes and indexes == sorted(indexes)                                  # best + its next chunk, in order
