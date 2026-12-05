"""The hit rule, the metrics and the isolation rules of the retrieval evaluation (backend/eval). Fake data only: no
database, no models."""
import pytest

from backend.eval import db, metrics

DOC = "SOP.docx"
ITEM = {"doc": DOC, "location": "section 5", "must_contain": ["Organic vapour respirator", "no synthetic"]}


def chunk(text, doc=DOC):
    return {"file_name": doc, "chunk_text": text, "page_number": 1, "chunk_index": 0}


def question(qid=1, answerable=True, expected=(ITEM,), lang="en"):
    return {"id": qid, "question": "q", "lang": lang, "answerable": answerable, "expected": list(expected)}


# ------------------------------------------------------------------------------------------------ the hit rule

def test_hit_needs_the_right_document_and_a_phrase():
    assert metrics.matches_item(chunk("Wear an organic vapour respirator."), ITEM)
    assert not metrics.matches_item(chunk("Wear an organic vapour respirator.", doc="other.docx"), ITEM)
    assert not metrics.matches_item(chunk("Wear gloves."), ITEM)


def test_hit_ignores_case_and_whitespace():
    assert metrics.matches_item(chunk("Organic\n  vapour\t respirator"), ITEM)
    assert metrics.matches_item(chunk("cotton coverall (No   Synthetic clothing)"), ITEM)
    assert metrics.matches_item(chunk("x", doc="sop.DOCX") | {"chunk_text": "no synthetic"}, ITEM)


def test_one_of_several_phrases_is_enough():
    item = {"doc": DOC, "location": "", "must_contain": ["alpha", "beta", "gamma"]}
    assert metrics.matches_item(chunk("only gamma here"), item)


# ------------------------------------------------------------------------------------------------- one question

def test_ranks_and_recall():
    two = [ITEM, {"doc": "b.pdf", "location": "", "must_contain": ["level 2"]}]
    ranked = [chunk("nothing"), chunk("organic vapour respirator"), chunk("x"), chunk("Level 2", doc="b.pdf")]
    s = metrics.score_question(question(expected=two), ranked, ranked[:2])
    assert s["hits"] == [False, True, False, True]
    assert s["first_hit_rank"] == 2
    assert s["recall5"] == 1.0            # both items inside the top 5
    assert s["sent_hit"] is True and s["false_not_found"] is False
    s = metrics.score_question(question(expected=two), ranked[:3], [])
    assert s["recall5"] == 0.5 and s["false_not_found"] is True and s["sent_hit"] is False


def test_no_hit_at_all():
    s = metrics.score_question(question(), [chunk("a"), chunk("b")], [chunk("a")])
    assert s["first_hit_rank"] is None and s["recall5"] == 0.0


def test_unanswerable_question():
    s = metrics.score_question(question(answerable=False, expected=()), [chunk("anything")], [])
    assert s["not_found_ok"] is True and s["first_hit_rank"] is None and s["false_not_found"] is None
    s = metrics.score_question(question(answerable=False, expected=()), [chunk("anything")], [chunk("anything")])
    assert s["not_found_ok"] is False


# ----------------------------------------------------------------------------------------------------- metrics

def scored(rank, lang="en", answerable=True, selected=1, recall=None):
    return {"id": 0, "lang": lang, "answerable": answerable, "first_hit_rank": rank,
            "recall5": (1.0 if rank and rank <= 5 else 0.0) if recall is None else recall, "selected_count": selected,
            "sent_hit": bool(rank) if answerable else None,
            "not_found_ok": (selected == 0) if not answerable else None,
            "false_not_found": (selected == 0) if answerable else None}


def test_summary_numbers():
    scores = [scored(1), scored(2), scored(4), scored(None), scored(None, answerable=False, selected=0),
              scored(None, answerable=False, selected=2)]
    m = metrics.summarize(scores, [100.0, 300.0])
    assert m["answerable"] == 4 and m["unanswerable"] == 2
    assert m["hit@1"] == 0.25 and m["hit@3"] == 0.5 and m["hit@5"] == 0.75
    assert m["mrr"] == pytest.approx((1 + 0.5 + 0.25 + 0) / 4)
    assert m["recall@5"] == 0.75
    assert m["not_found_accuracy"] == 0.5
    assert m["false_not_found"] == 0.0
    assert m["avg_search_ms"] == 200.0 and m["max_search_ms"] == 300.0


def test_false_not_found_counts_answerable_questions_with_nothing_selected():
    m = metrics.summarize([scored(1, selected=0), scored(1, selected=3)], [1.0, 1.0])
    assert m["false_not_found"] == 0.5


def test_empty_groups_give_none_not_zero():
    m = metrics.summarize([scored(None, answerable=False, selected=0)], [5.0])
    assert m["hit@1"] is None and m["mrr"] is None and m["false_not_found"] is None
    assert m["not_found_accuracy"] == 1.0


def test_per_language():
    scores = [dict(scored(1), id=1, lang="en"), dict(scored(None), id=2, lang="ur")]
    by = metrics.summarize_by_lang(scores, {1: 10.0, 2: 20.0})
    assert by["all"]["hit@1"] == 0.5 and by["en"]["hit@1"] == 1.0 and by["ur"]["hit@1"] == 0.0
    assert "mixed" not in by and by["ur"]["avg_search_ms"] == 20.0


def test_compare_improved_worse_same():
    assert metrics.compare_questions(scored(3), scored(1)) == "improved"
    assert metrics.compare_questions(scored(1), scored(None)) == "worse"
    assert metrics.compare_questions(scored(2), scored(2)) == "same"
    assert metrics.compare_questions(scored(None, answerable=False, selected=2), scored(None, answerable=False, selected=0)) == "improved"


# ------------------------------------------------------------------------------------------------ the set file

def test_set_validation():
    good = {"id": 1, "question": "q", "lang": "en", "answerable": True, "expected": [ITEM]}
    assert metrics.validate_set([good]) == []
    assert metrics.validate_set([good, dict(good)])                                   # duplicate id
    assert metrics.validate_set([dict(good, lang="fr")])
    assert metrics.validate_set([dict(good, expected=[])])                           # answerable without expectations
    assert metrics.validate_set([dict(good, answerable=False)])                      # unanswerable with expectations
    assert metrics.validate_set([dict(good, expected=[{"doc": DOC, "must_contain": []}])])


# ---------------------------------------------------------------------------------------------------- isolation

def test_the_real_database_is_refused_as_evaluation_database():
    with pytest.raises(db.EvalDatabaseError):
        db.check_name("safety_ai", real="safety_ai")
    with pytest.raises(db.EvalDatabaseError):
        db.check_name("SAFETY_AI", real="safety_ai")
    with pytest.raises(db.EvalDatabaseError):
        db.check_name("production", real="safety_ai")        # no 'eval' in the name
    db.check_name("safety_eval", real="safety_ai")


def test_the_guard_only_lets_the_evaluation_database_through():
    ok = db.allowed_connection
    assert ok("safety_eval", "safety_app", "safety_eval", "postgres", False)
    assert not ok("safety_ai", "safety_app", "safety_eval", "postgres", False)
    assert not ok("postgres", "postgres", "safety_eval", "postgres", False)          # only while creating
    assert ok("postgres", "postgres", "safety_eval", "postgres", True)
    assert not ok("postgres", "safety_app", "safety_eval", "postgres", True)         # and only as the administrator
    assert not ok("safety_ai", "postgres", "safety_eval", "postgres", True)
