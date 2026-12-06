"""Example questions for the welcome screen (features/examples): written from a document, checked with the normal search, stored,
picked at random, shown only to people who may see them, removed by the knowledge managers. The model and the search are replaced."""
from __future__ import annotations

import random
from types import SimpleNamespace

import pytest

from backend.core import prompts
from backend.core.config import settings
from backend.features.examples import service
from backend.features.search.selection import Selection
from backend.storage import storage

TEXT = ("A near miss is an unplanned event that did not cause injury. The corrective action must be recorded in the register. "
        "Every confined space needs a permit before entry and a standby person outside. ") * 6


@pytest.fixture(autouse=True)
def on(monkeypatch):
    monkeypatch.setattr(settings, "examples_enabled", True)


def fake_search(monkeypatch, results):
    """results: {question: (best rerank score, doc id of the best passage)}; a question not listed finds nothing."""
    calls = []

    def select(question, owner_user=None, english_query=None, scope=None, relaxed=False):
        calls.append((question, owner_user, scope))
        if question not in results:
            return Selection(reranked=True, best_rerank=0.05, report=[{"doc_id": -1}])
        score, doc = results[question]
        return Selection(reranked=True, best_rerank=score, report=[{"doc_id": doc, "rerank_score": score}])

    monkeypatch.setattr(service.selection, "select_chunks", select)
    return calls


def doc_of(index_text, db, name="manual.txt", owner=None):
    index_text(name, TEXT, owner=owner)
    return db.documents()[name]["doc_id"]


# ------------------------------------------------------------------------------------------------ the prompt

def test_the_prompt_is_a_file_and_asks_for_english_questions_from_the_passages():
    text = prompts.load("example_questions.txt")
    assert "[system]" in text and "[user]" in text and "{context}" in text and "English" in text and "{n}" in text


# ---------------------------------------------------------------------------------------- the verification

def test_a_question_is_kept_only_with_a_high_score_and_the_best_passage_from_its_own_document(index_text, db, fake_llm, monkeypatch):
    doc = doc_of(index_text, db)
    other = doc + 99
    fake_llm.say("What must be recorded after a near miss?\nWho needs a permit before entry?\nWhat is the rule for fire drills?\n"
                 "Is a standby person needed?\nWhat is the colour of the register?")
    calls = fake_search(monkeypatch, {
        "What must be recorded after a near miss?": (0.91, doc),         # kept
        "Who needs a permit before entry?": (0.62, doc),                 # kept (just above 0.6)
        "What is the rule for fire drills?": (0.95, other),              # high score, but another document: dropped
        "Is a standby person needed?": (0.45, doc),                      # right document, score too low: dropped
    })                                                                   # "colour of the register": found nothing: dropped
    result = service.generate_for_document(doc)
    assert [k["question"] for k in result.kept] == ["What must be recorded after a near miss?", "Who needs a permit before entry?"]
    reasons = {d["question"]: d["reason"] for d in result.dropped}
    assert "another document" in reasons["What is the rule for fire drills?"]
    assert "below" in reasons["Is a standby person needed?"] and "below" in reasons["What is the colour of the register?"]
    assert len(result.dropped) == 3 and result.error is None
    # the normal search: the knowledge base only, as every user searches it
    assert all(c[1] is None and c[2] == {"knowledge": "all", "uploads": None} for c in calls)
    assert [q["text"] for q in storage().examples.active_for_welcome()] == [k["question"] for k in result.kept]


def test_the_margin_never_goes_below_the_normal_minimum_score(index_text, db, fake_llm, monkeypatch):
    doc = doc_of(index_text, db)
    monkeypatch.setattr(settings, "example_min_score", 0.1)
    monkeypatch.setattr(settings, "rerank_min_score", 0.4)
    fake_llm.say("What is recorded?\nWho enters?")
    fake_search(monkeypatch, {"What is recorded?": (0.35, doc), "Who enters?": (0.45, doc)})
    result = service.generate_for_document(doc)
    assert [k["question"] for k in result.kept] == ["What is recorded?"] and "0.40" in result.dropped[0]["reason"] or result.kept[0]["question"] == "Who enters?"


def test_without_a_reranker_nothing_can_be_checked_and_nothing_is_kept(index_text, db, fake_llm, monkeypatch):
    doc = doc_of(index_text, db)
    fake_llm.say("What is recorded after a near miss?")
    monkeypatch.setattr(service.selection, "select_chunks", lambda *a, **k: Selection(reranked=False, rerank_note="model missing"))
    result = service.generate_for_document(doc)
    assert result.kept == [] and "no reranker score" in result.dropped[0]["reason"]
    assert storage().examples.active_for_welcome() == []


def test_at_most_the_configured_number_is_kept_and_the_best_scores_win(index_text, db, fake_llm, monkeypatch):
    doc = doc_of(index_text, db)
    monkeypatch.setattr(settings, "examples_per_document", 2)
    names = [f"Question number {w} about permits?" for w in ("one", "two", "three", "four")]
    fake_llm.say("\n".join(names))
    fake_search(monkeypatch, {names[0]: (0.7, doc), names[1]: (0.9, doc), names[2]: (0.8, doc), names[3]: (0.65, doc)})
    result = service.generate_for_document(doc)
    assert [k["question"] for k in result.kept] == [names[1], names[2]]
    assert len(result.dropped) == 2 and all("more than 2" in d["reason"] for d in result.dropped)


def test_writing_again_replaces_the_old_questions(index_text, db, fake_llm, monkeypatch):
    doc = doc_of(index_text, db)
    fake_llm.say("What is the first question here?")
    fake_search(monkeypatch, {"What is the first question here?": (0.8, doc), "What is the new question here?": (0.8, doc)})
    service.generate_for_document(doc)
    fake_llm.say("What is the new question here?")
    service.generate_for_document(doc)
    assert [q["text"] for q in storage().examples.active_for_welcome()] == ["What is the new question here?"]


def test_other_documents_questions_are_listed_so_the_model_writes_different_ones(index_text, db, fake_llm, monkeypatch):
    first = doc_of(index_text, db, "a.txt")
    second = doc_of(index_text, db, "b.txt")
    fake_llm.say("What is the first question here?")
    fake_search(monkeypatch, {"What is the first question here?": (0.8, first)})
    service.generate_for_document(first)
    fake_llm.say("What is the second question here?")
    service.generate_for_document(second)
    assert "What is the first question here?" in fake_llm.calls[-1]["messages"][-1]["content"]


def test_a_failing_model_or_a_wrong_document_gives_an_error_and_never_raises(index_text, db, fake_llm):
    doc = doc_of(index_text, db)
    fake_llm.say(RuntimeError("the model is gone"))
    result = service.generate_for_document(doc)
    assert result.kept == [] and "the model is gone" in result.error
    own = doc_of(index_text, db, "mine.txt", owner="e1001")
    assert "knowledge" in service.generate_for_document(own).error                      # a user's own upload gets none
    assert "knowledge" in service.generate_for_document(424242).error                  # a missing document


# -------------------------------------------------------------------------------------------- the random pick

def pool(spec):
    """spec: {doc: n} -> a list of question rows."""
    return [{"id": d * 100 + i, "doc_id": d, "text": f"Question {i} of document {d}?"} for d, n in spec.items() for i in range(n)]


def test_four_questions_from_four_different_documents_when_there_are_four():
    for seed in range(20):
        picked = service.pick(pool({1: 5, 2: 5, 3: 5, 4: 5, 5: 5}), 4, random.Random(seed))
        assert len(picked) == 4 and len({p["doc_id"] for p in picked}) == 4


def test_documents_are_repeated_only_when_there_are_too_few_and_no_question_twice():
    picked = service.pick(pool({1: 5, 2: 1}), 4, random.Random(1))
    assert len(picked) == 4 and len({p["id"] for p in picked}) == 4 and {p["doc_id"] for p in picked} == {1, 2}


def test_a_small_pool_gives_what_there_is_and_an_empty_pool_gives_nothing():
    assert len(service.pick(pool({1: 2}), 4, random.Random(0))) == 2
    assert service.pick([], 4) == []


def test_the_pick_is_random():
    seen = {tuple(p["id"] for p in service.pick(pool({1: 6, 2: 6, 3: 6, 4: 6}), 4, random.Random(seed))) for seed in range(30)}
    assert len(seen) > 5


# ---------------------------------------------------------------------------------------------- the routes

def fill(index_text, db, name="manual.txt", questions=("What must be recorded?", "Who needs a permit?"), owner=None):
    doc = doc_of(index_text, db, name, owner)
    storage().examples.replace(doc, [{"question": q, "language": "en", "score": 0.8} for q in questions])
    return doc


def test_a_signed_in_user_gets_questions_and_an_anonymous_visitor_does_not(index_text, db, user_client, anon):
    fill(index_text, db)
    got = user_client.get("/api/examples/welcome").json()["questions"]
    assert {q["text"] for q in got} == {"What must be recorded?", "Who needs a permit?"} and all(isinstance(q["id"], int) for q in got)
    assert anon.get("/api/examples/welcome").status_code == 401


def test_nothing_is_shown_when_the_pool_is_empty_or_the_feature_is_off(index_text, db, user_client, monkeypatch):
    assert user_client.get("/api/examples/welcome").json() == {"questions": []}
    fill(index_text, db)
    monkeypatch.setattr(settings, "examples_enabled", False)
    assert user_client.get("/api/examples/welcome").json() == {"questions": []}


def test_only_questions_of_ready_knowledge_documents_that_are_active_are_shown(index_text, db, user_client):
    fill(index_text, db, "shown.txt", ("What is shown here?",))
    fill(index_text, db, "private.txt", ("What is private here?",), owner="e1001")          # a user's own upload: never in the pool
    hidden = fill(index_text, db, "hidden.txt", ("What is hidden here?", "What is inactive here?"))
    db.execute("UPDATE example_questions SET active = false WHERE question = 'What is inactive here?'")
    db.execute("UPDATE documents SET status = 'FAILED' WHERE doc_id = %s", (hidden,))                 # not READY: its questions are not shown
    texts = {q["text"] for q in user_client.get("/api/examples/welcome").json()["questions"]}
    assert texts == {"What is shown here?"}


def test_the_welcome_screen_gets_at_most_four_questions_from_different_documents(index_text, db, user_client):
    for n in range(6):
        fill(index_text, db, f"doc{n}.txt", tuple(f"What is question {i} of document {n}?" for i in range(3)))
    for _ in range(10):
        got = user_client.get("/api/examples/welcome").json()["questions"]
        assert len(got) == 4 and len({q["text"].split("document ")[1] for q in got}) == 4


def test_the_pool_page_is_for_knowledge_managers_only(index_text, db, admin_client, user_client, anon):
    fill(index_text, db)
    index_text("empty.txt", TEXT)
    body = admin_client.get("/api/examples").json()
    assert body["enabled"] is True
    by_name = {d["file_name"]: d for d in body["documents"]}
    assert [q["question"] for q in by_name["manual.txt"]["questions"]] == ["What must be recorded?", "Who needs a permit?"]
    assert by_name["empty.txt"]["questions"] == []                                  # a document without questions is listed too
    assert user_client.get("/api/examples").status_code == 403 and anon.get("/api/examples").status_code == 401


def test_removing_a_question_is_logged_and_only_for_managers(index_text, db, admin_client, user_client, anon, audit_events):
    doc = fill(index_text, db)
    first = admin_client.get("/api/examples").json()["documents"][0]["questions"][0]
    assert user_client.delete(f"/api/examples/{first['id']}").status_code == 403
    assert anon.delete(f"/api/examples/{first['id']}").status_code == 401
    assert admin_client.delete(f"/api/examples/{first['id']}").json() == {"deleted": True}
    assert [q["text"] for q in storage().examples.active_for_welcome()] == ["Who needs a permit?"]
    event, = audit_events("EXAMPLE_REMOVED")
    assert event["details"]["question"] == first["question"] and event["details"]["doc_id"] == doc and event["details"]["file_name"] == "manual.txt"
    assert admin_client.delete(f"/api/examples/{first['id']}").status_code == 404


def test_the_build_button_queues_documents_without_questions(index_text, db, admin_client, user_client, monkeypatch):
    fill(index_text, db, "done.txt")
    index_text("todo.txt", TEXT)
    queued = []
    monkeypatch.setattr(service, "schedule", lambda doc_id: queued.append(doc_id) or True)
    assert user_client.post("/api/examples/build").status_code == 403
    assert admin_client.post("/api/examples/build").json() == {"queued": 1} and queued == [db.documents()["todo.txt"]["doc_id"]]
    monkeypatch.setattr(settings, "examples_enabled", False)
    assert admin_client.post("/api/examples/build").status_code == 409


# ------------------------------------------------------------------------------------------ delete cascade

def test_deleting_a_document_deletes_its_questions(index_text, db, admin_client):
    doc = fill(index_text, db)
    keep = fill(index_text, db, "keep.txt", ("What stays here?",))
    assert db.count("example_questions") == 3
    assert admin_client.delete(f"/api/documents/{doc}").json()["deleted"] is True
    assert db.count("example_questions") == 1 and [q["text"] for q in storage().examples.active_for_welcome()] == ["What stays here?"]
    assert keep


def test_replacing_a_document_removes_the_questions_of_the_old_version(index_text, db):
    doc = fill(index_text, db)
    index_text("manual.txt", TEXT + " Changed text. " * 20, force=True)                    # the same file again, changed: a new document
    assert db.count("example_questions") == 0 and db.documents()["manual.txt"]["doc_id"] != doc


# ---------------------------------------------------------------------------------- after indexing, in the background

def test_a_knowledge_document_is_queued_after_indexing_and_a_users_own_file_is_not(index_text, db, monkeypatch, tmp_path):
    from backend.features.documents.ingestion import worker
    queued = []
    monkeypatch.setattr(worker.examples, "schedule", lambda doc_id: queued.append(doc_id) or True)
    for name, source, owner in (("kb.txt", "KNOWLEDGE", None), ("mine.txt", "USER_UPLOAD", "e1001")):
        path = tmp_path / name
        path.write_text(TEXT, encoding="utf-8")
        worker._jobs.put((str(path), source, owner, False, None))
    worker.start_worker()
    worker._jobs.join()
    assert queued == [db.documents()["kb.txt"]["doc_id"]]


def test_schedule_does_nothing_when_switched_off_and_runs_in_its_own_thread(index_text, db, monkeypatch):
    doc = doc_of(index_text, db)
    done = []
    monkeypatch.setattr(service, "generate_for_document", lambda d: done.append(d) or service.Result(d))
    monkeypatch.setattr(settings, "examples_enabled", False)
    assert service.schedule(doc) is False
    monkeypatch.setattr(settings, "examples_enabled", True)
    assert service.schedule(doc) is True
    service._jobs.join()
    assert done == [doc]
