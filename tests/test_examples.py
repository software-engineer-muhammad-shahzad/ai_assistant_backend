"""Example questions for the welcome screen (features/examples): how many per document and from where, the wording check, the search check,
the random pick, what users see, and what the administrator can do (add, edit, hide, remove, replace). The model and the search are replaced."""
from __future__ import annotations

import random
import re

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


def fake_search(monkeypatch, results, default=None):
    """results: {question: (best rerank score, doc id of the best passage)}; a question not listed finds `default` (nothing by default)."""
    calls = []

    def select(question, owner_user=None, english_query=None, scope=None, relaxed=False):
        calls.append((question, owner_user, scope))
        score, doc = results.get(question, default or (0.05, -1))
        return Selection(reranked=True, best_rerank=score, report=[{"doc_id": doc, "rerank_score": score}])

    monkeypatch.setattr(service.selection, "select_chunks", select)
    return calls


def doc_of(index_text, db, name="manual.txt", owner=None, text=TEXT):
    index_text(name, text, owner=owner)
    return db.documents()[name]["doc_id"]


def big_text(sections):
    """A document of `sections` parts; every part says which rule number it is, so a test can see which parts the model was shown."""
    return "\n\n".join(f"Rule number {i} says that the work of part {i} needs a permit and a record. " * 14 for i in range(sections))


def fill(index_text, db, name="manual.txt", questions=("What must be recorded?", "Who needs a permit?"), source="auto", owner=None, active=True):
    doc = db.documents()[name]["doc_id"] if name in db.documents() else doc_of(index_text, db, name, owner)
    for q in questions:
        storage().examples.add(doc, q, source, True, 0.8, active)
    return doc


# ------------------------------------------------------------------------------------------------ the prompt

def test_the_prompt_is_a_file_that_forbids_pointing_at_the_source():
    text = prompts.load("example_questions.txt")
    assert "[system]" in text and "[user]" in text and "{context}" in text and "English" in text and "{n}" in text
    assert "NEVER refer to the source" in text and "the handbook" in text and "stand on its own" in text


# --------------------------------------------------------------------------------------------- how many

@pytest.mark.parametrize("kind, pages, chars, expected", [
    ("pdf", 10, 5000, 3),            # fewer than the minimum
    ("pdf", 60, 0, 3),               # 60 / 20
    ("pdf", 100, 0, 5),
    ("pdf", 230, 0, 12),
    ("pdf", 1000, 0, 15),            # more than the maximum
    ("pptx", 40, 0, 3),
    ("docx", 1, 30_000, 3),          # a Word file has no pages: 30 000 characters are about 10 pages
    ("docx", 1, 600_000, 10),        # about 200 pages
    ("xlsx", None, 6_000_000, 15),
])
def test_the_number_of_questions_grows_with_the_size_of_the_document(kind, pages, chars, expected):
    assert service.target_count(kind, pages, chars) == expected


def test_the_formula_follows_the_settings(monkeypatch):
    monkeypatch.setattr(settings, "examples_pages_per_question", 10)
    monkeypatch.setattr(settings, "examples_min_per_doc", 2)
    monkeypatch.setattr(settings, "examples_max_per_doc", 6)
    assert [service.target_count("pdf", p, 0) for p in (5, 20, 40, 400)] == [2, 2, 4, 6]


def test_a_document_without_pages_uses_its_text_length(index_text, db):
    doc = doc_of(index_text, db, text=big_text(80))
    info = storage().examples.document(doc)
    assert info["file_type"] == "txt" and info["chars"] > 60_000
    assert service.size_in_pages(info["file_type"], info["page_count"], info["chars"]) == pytest.approx(info["chars"] / 3000)
    assert service.size_in_pages("pdf", 40, 1000) == 40


# ------------------------------------------------------------------------------------------------ from where

def test_the_questions_are_written_from_passages_spread_over_the_whole_document(index_text, db, fake_llm, monkeypatch):
    monkeypatch.setattr(settings, "examples_pages_per_question", 1)          # a big document: the maximum number of questions
    monkeypatch.setattr(settings, "examples_max_per_doc", 10)
    doc = doc_of(index_text, db, text=big_text(120))
    fake_llm.say("What is needed for the first part?", "What is needed for the last part?", "x", "y")      # 2 calls per round, nothing is verified
    fake_search(monkeypatch, {})
    result = service.generate_for_document(doc)
    assert result.wanted == 10
    first_round = [c["messages"][-1]["content"] for c in fake_llm.calls[:2]]       # 10 questions = 2 slices of the document = 2 model calls
    numbers = [sorted({int(n) for n in re.findall(r"Rule number (\d+)", text)}) for text in first_round]
    assert numbers[0] and numbers[1] and max(numbers[0]) < min(numbers[1])           # the first call read the first half, the second the other half
    assert min(numbers[0]) < 40 and max(numbers[1]) > 80                              # and together they reach from the start to the end


def test_a_small_document_is_read_in_one_slice_per_round(index_text, db, fake_llm, monkeypatch):
    doc = doc_of(index_text, db)
    fake_llm.say("What is recorded?", "What is permitted?")
    fake_search(monkeypatch, {})
    service.generate_for_document(doc)
    assert len(fake_llm.calls) == 2                      # nothing was verified, so a second round asked once more (one slice each)


def test_slices_and_spread_cover_the_whole_list():
    items = list(range(100))
    parts = service.slices(items, 4)
    assert [len(p) for p in parts] == [25, 25, 25, 25] and sum(parts, []) == items
    assert service.slices([1, 2], 5) == [[1], [2]] and service.slices([], 3) == []
    picked = service.spread(items, 4)
    assert len(picked) == 4 and picked[0] < 25 and picked[-1] > 75
    assert service.spread(items, 4, shift=1) != picked and service.spread([1, 2], 4) == [1, 2]


# ------------------------------------------------------------------------------------------------ wording

@pytest.mark.parametrize("question", [
    "What does the handbook say about gloves?", "According to the SOP, who signs the permit?", "What is required in this document?",
    "Who approves changes to the manual?", "What is listed in the above section?", "And for solvents?", "What does it say about permits?",
    "How long is the fire watch as mentioned above?", "What does the guidebook require?", "The document lists which limits?",
])
def test_questions_that_point_at_their_source_are_rejected(question):
    assert service.wording_problem(question)


@pytest.mark.parametrize("question", [
    "What PPE is required under PBR-138 B for acids?", "How is a risk assessment reviewed in the HIRM Guidebook?",
    "What is the Manual of PN Safety used for?", "What is the procedure for spills?", "How often is the safety policy reviewed?",
    "Who is the HSE officer for Plant C?", "What are the four pillars of the PN Safety Strategy?",
])
def test_a_real_name_or_number_and_ordinary_words_are_fine(question):
    assert service.wording_problem(question) is None


def test_a_rejected_question_is_replaced_in_a_second_round(index_text, db, fake_llm, monkeypatch):
    doc = doc_of(index_text, db)
    good = ["What must be recorded after a near miss?", "Who needs a permit before confined space entry?", "Where must the standby person stand?"]
    fake_llm.say("What does the handbook say about near misses?\nAccording to the SOP, who records it?\n" + good[0] + "\n" + good[1]
                 + "\nWhat does it say about permits?")
    fake_llm.say(good[2])                                                      # the replacement asked for in round 2
    fake_search(monkeypatch, {q: (0.9, doc) for q in good})
    result = service.generate_for_document(doc)
    assert sorted(k["question"] for k in result.kept) == sorted(good)
    assert sum("wording" in d["reason"] for d in result.dropped) == 3
    assert "What does the handbook say about near misses?" in fake_llm.calls[1]["messages"][-1]["content"]      # not written again


def test_near_repeats_inside_the_pool_are_not_kept(index_text, db, fake_llm, monkeypatch):
    doc = doc_of(index_text, db)
    a, b, c, d = ("What must be recorded after a near miss?", "What should be recorded after a near miss?",
                  "Who needs a permit before confined space entry?", "Where does the standby person stand outside?")
    fake_llm.say("\n".join((a, b, c, d)))
    fake_search(monkeypatch, {q: (0.9, doc) for q in (a, b, c, d)})
    result = service.generate_for_document(doc)
    kept = [k["question"] for k in result.kept]
    assert a in kept and b not in kept and {c, d} <= set(kept)


# ---------------------------------------------------------------------------------------- the verification

def test_a_question_is_kept_only_with_a_high_score_and_the_best_passage_from_its_own_document(index_text, db, fake_llm, monkeypatch):
    doc = doc_of(index_text, db)
    fake_llm.say("What must be recorded after a near miss?\nWho needs a permit before entry?\nWhat is the rule for fire drills?\n"
                 "Is a standby person needed?\nWhat is the colour of the register?")
    calls = fake_search(monkeypatch, {
        "What must be recorded after a near miss?": (0.91, doc),         # kept
        "Who needs a permit before entry?": (0.62, doc),                 # kept (just above 0.6)
        "What is the rule for fire drills?": (0.95, doc + 99),           # high score, but another document: dropped
        "Is a standby person needed?": (0.45, doc),                      # right document, score too low: dropped
    })
    fake_llm.say("Who signs the entry register at the gate?")            # round 2 (only 2 of 3 kept); the search finds nothing for it
    result = service.generate_for_document(doc)
    assert [k["question"] for k in result.kept] == ["What must be recorded after a near miss?", "Who needs a permit before entry?"]
    reasons = {d["question"]: d["reason"] for d in result.dropped}
    assert "another document" in reasons["What is the rule for fire drills?"]
    assert "no clear answer" in reasons["Is a standby person needed?"] and "no clear answer" in reasons["What is the colour of the register?"]
    assert all(c[1] is None and c[2] == {"knowledge": "all", "uploads": None} for c in calls)      # the knowledge base only, as every user searches it
    assert [q["text"] for q in storage().examples.active_for_welcome()] == [k["question"] for k in result.kept]


def test_the_margin_never_goes_below_the_normal_minimum_score(index_text, db, monkeypatch):
    doc = doc_of(index_text, db)
    monkeypatch.setattr(settings, "example_min_score", 0.1)
    monkeypatch.setattr(settings, "rerank_min_score", 0.4)
    fake_search(monkeypatch, {"What is recorded after a miss?": (0.35, doc), "Who enters the space first?": (0.45, doc)})
    assert service.verify("What is recorded after a miss?", doc)["ok"] is False
    assert service.verify("Who enters the space first?", doc)["ok"] is True
    assert service.verify("Who enters the space first?", None)["ok"] is True                # a general question needs no particular document


def test_without_a_reranker_nothing_can_be_checked_and_nothing_is_kept(index_text, db, fake_llm, monkeypatch):
    doc = doc_of(index_text, db)
    fake_llm.say("What is recorded after a near miss?", "What is permitted after a near miss?")
    monkeypatch.setattr(service.selection, "select_chunks", lambda *a, **k: Selection(reranked=False, rerank_note="model missing"))
    result = service.generate_for_document(doc)
    assert result.kept == [] and "no reranker score" in result.dropped[0]["reason"]
    assert storage().examples.active_for_welcome() == []


def test_at_most_the_wanted_number_is_kept(index_text, db, fake_llm, monkeypatch):
    doc = doc_of(index_text, db)
    names = ["Who signs the entry permit?", "Where is the register kept?", "When is the atmosphere tested?",
             "How long does the standby person stay outside?", "What gloves are worn near acids?"]
    fake_llm.say("\n".join(names))
    fake_search(monkeypatch, {n: (0.9, doc) for n in names})
    result = service.generate_for_document(doc)                       # a small document: the minimum of 3
    assert result.wanted == 3 and len(result.kept) == 3
    assert len(result.dropped) == 2 and all("more than 3" in d["reason"] for d in result.dropped)


def test_a_failing_model_or_a_wrong_document_gives_an_error_and_never_raises(index_text, db, fake_llm):
    doc = doc_of(index_text, db)
    fake_llm.say(RuntimeError("the model is gone"))
    result = service.generate_for_document(doc)
    assert result.kept == [] and "the model is gone" in result.error
    own = doc_of(index_text, db, "mine.txt", owner="e1001")
    assert "knowledge" in service.generate_for_document(own).error                      # a user's own upload gets none
    assert "knowledge" in service.generate_for_document(424242).error                  # a missing document


# -------------------------------------------------------------------------- a rebuild keeps what the admin decided

def test_removed_questions_never_come_back_in_a_rebuild(index_text, db, fake_llm, monkeypatch):
    doc = fill(index_text, db, questions=("What must be recorded after a near miss?", "Who needs a permit before entry?"))
    removed = storage().examples.questions_of(doc)[0]
    assert storage().examples.delete(removed["id"]) is True
    assert storage().examples.removed_questions(doc) == [removed["question"]]
    fresh = ["Where does the standby person stand?", "How is the register kept?", "When is a permit signed?"]
    fake_llm.say(removed["question"] + "\n" + removed["question"].replace("What must", "What should") + "\n" + "\n".join(fresh))
    fake_search(monkeypatch, {q: (0.9, doc) for q in [removed["question"], *fresh]})
    result = service.generate_for_document(doc)
    texts = [q["question"] for q in storage().examples.questions_of(doc)]
    assert not any("recorded after a near miss" in t for t in texts)                       # not the question, not a rephrasing
    assert removed["question"] in fake_llm.calls[0]["messages"][-1]["content"]              # the model is told not to write it
    assert sorted(texts) == sorted(fresh) and len(result.kept) == 3


def test_manual_and_hidden_questions_survive_a_rebuild(index_text, db, fake_llm, monkeypatch):
    doc = fill(index_text, db, questions=("Who is the officer in charge of permits?",), source="manual")
    fill(index_text, db, questions=("What is the old rule about drills?",), active=False)
    fill(index_text, db, questions=("What was written automatically before?",))
    new = ["Where does the standby person stand?", "How is the register kept?", "When is a permit signed?"]
    fake_llm.say("\n".join(new))
    fake_search(monkeypatch, {q: (0.9, doc) for q in new})
    service.generate_for_document(doc)
    rows = {q["question"]: q for q in storage().examples.questions_of(doc)}
    assert rows["Who is the officer in charge of permits?"]["source"] == "manual" and rows["Who is the officer in charge of permits?"]["active"]
    assert rows["What is the old rule about drills?"]["active"] is False
    assert "What was written automatically before?" not in rows                           # the shown automatic ones are replaced
    assert set(new) <= set(rows)
    assert "Who is the officer in charge of permits?" in fake_llm.calls[0]["messages"][-1]["content"]      # and not repeated by the model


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


def test_the_pick_is_random_and_general_questions_count_as_one_more_source():
    seen = {tuple(p["id"] for p in service.pick(pool({1: 6, 2: 6, 3: 6, 4: 6}), 4, random.Random(seed))) for seed in range(30)}
    assert len(seen) > 5
    mixed = pool({1: 3}) + [{"id": 900, "doc_id": None, "text": "A general question?"}]
    assert {p["doc_id"] for p in service.pick(mixed, 4, random.Random(0))} == {1, None}


# ---------------------------------------------------------------------------------------- what users see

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


def test_hidden_questions_are_never_displayed_and_only_ready_knowledge_documents_count(index_text, db, user_client):
    fill(index_text, db, "shown.txt", ("What is shown here?",))
    fill(index_text, db, "private.txt", ("What is private here?",), owner="e1001")          # a user's own upload: never in the pool
    fill(index_text, db, "hide.txt", ("What is hidden here?",), active=False)
    failed = fill(index_text, db, "failed.txt", ("What is failed here?",))
    db.execute("UPDATE documents SET status = 'FAILED' WHERE doc_id = %s", (failed,))
    storage().examples.add(None, "What is a general question?", "manual", True, 0.9)
    texts = {q["text"] for q in user_client.get("/api/examples/welcome").json()["questions"]}
    assert texts == {"What is shown here?", "What is a general question?"}


def test_the_welcome_screen_gets_at_most_four_questions_from_different_documents(index_text, db, user_client):
    for n in range(6):
        fill(index_text, db, f"doc{n}.txt", tuple(f"What is question {i} of document {n}?" for i in range(3)))
    for _ in range(10):
        got = user_client.get("/api/examples/welcome").json()["questions"]
        assert len(got) == 4 and len({q["text"].split("document ")[1] for q in got}) == 4


# ------------------------------------------------------------------------------------------- the admin routes

def test_every_admin_route_is_for_administrators_only(index_text, db, admin_client, user_client, anon):
    doc = fill(index_text, db)
    qid = storage().examples.questions_of(doc)[0]["id"]
    for client, status in ((user_client, 403), (anon, 401)):
        assert client.get("/api/examples").status_code == status
        assert client.post("/api/examples", json={"question": "What is a good question?", "doc_id": doc}).status_code == status
        assert client.patch(f"/api/examples/{qid}", json={"active": False}).status_code == status
        assert client.delete(f"/api/examples/{qid}").status_code == status
        assert client.post(f"/api/examples/{qid}/replace").status_code == status
        assert client.post("/api/examples/build").status_code == status
    assert admin_client.get("/api/examples").status_code == 200 and storage().examples.get(qid) is not None


def test_the_pool_page_lists_every_question_with_source_status_and_date(index_text, db, admin_client):
    doc = fill(index_text, db)
    storage().examples.add(doc, "Who is the officer of the watch?", "manual", False, None, False)
    storage().examples.add(None, "A general question about safety?", "manual", True, 0.9)
    index_text("empty.txt", TEXT)
    body = admin_client.get("/api/examples").json()
    assert body["enabled"] is True
    by_name = {d["file_name"]: d for d in body["documents"]}
    manual = by_name["manual.txt"]
    assert manual["target"] == 3 and manual["general"] is False
    rows = {q["question"]: q for q in manual["questions"]}
    assert rows["What must be recorded?"]["source"] == "auto" and rows["What must be recorded?"]["active"] is True and rows["What must be recorded?"]["verified"] is True
    watch = rows["Who is the officer of the watch?"]
    assert watch["source"] == "manual" and watch["active"] is False and watch["verified"] is False
    assert rows["What must be recorded?"]["created_at"]
    assert by_name["empty.txt"]["questions"] == []                                  # a document without questions is listed too
    assert body["documents"][-1]["general"] is True and [q["question"] for q in body["documents"][-1]["questions"]] == ["A general question about safety?"]


def test_adding_a_question_verifies_it_and_a_failure_asks_before_saving(index_text, db, admin_client, audit_events, monkeypatch):
    doc = fill(index_text, db)
    fake_search(monkeypatch, {"What does a standby person do?": (0.9, doc), "What is the capital of France?": (0.1, doc),
                              "Who runs the other plant?": (0.9, doc + 5)})
    ok = admin_client.post("/api/examples", json={"question": "What does a standby person do?", "doc_id": doc}).json()
    assert ok["saved"] is True and ok["verified"] is True and ok["question"]["source"] == "manual" and ok["question"]["active"] is True
    bad = admin_client.post("/api/examples", json={"question": "What is the capital of France?", "doc_id": doc}).json()
    assert bad["saved"] is False and "not verified" in bad["warning"] and "no clear answer" in bad["reason"]
    assert "What is the capital of France?" not in [q["question"] for q in storage().examples.questions_of(doc)]
    other = admin_client.post("/api/examples", json={"question": "Who runs the other plant?", "doc_id": doc}).json()
    assert other["saved"] is False and "another document" in other["reason"]
    forced = admin_client.post("/api/examples", json={"question": "What is the capital of France?", "doc_id": doc, "save_anyway": True}).json()
    assert forced["saved"] is True and forced["verified"] is False and forced["question"]["verified"] is False
    events = audit_events("EXAMPLE_ADDED")
    assert len(events) == 2 and {e["details"]["verified"] for e in events} == {True, False} and events[0]["details"]["file_name"] == "manual.txt"


def test_a_general_question_is_not_tied_to_a_document_and_wrong_input_is_refused(index_text, db, admin_client, monkeypatch):
    doc = fill(index_text, db)
    fake_search(monkeypatch, {"What must every worker know about permits?": (0.8, doc + 7)})
    got = admin_client.post("/api/examples", json={"question": "What must every worker know about permits?", "doc_id": None}).json()
    assert got["saved"] is True and got["verified"] is True
    assert storage().examples.get(got["question"]["id"])["doc_id"] is None
    assert admin_client.post("/api/examples", json={"question": "  ", "doc_id": doc}).status_code == 422
    assert admin_client.post("/api/examples", json={"question": "Hi", "doc_id": doc}).status_code == 422
    assert admin_client.post("/api/examples", json={"question": "What is this about?", "doc_id": 99999}).status_code == 422
    own = doc_of(index_text, db, "mine.txt", owner="e1001")
    assert admin_client.post("/api/examples", json={"question": "What is in my file?", "doc_id": own}).status_code == 422


def test_editing_the_wording_verifies_again_and_a_failure_warns(index_text, db, admin_client, audit_events, monkeypatch):
    doc = fill(index_text, db)
    qid = storage().examples.questions_of(doc)[0]["id"]
    fake_search(monkeypatch, {"What has to be recorded after a near miss?": (0.9, doc), "What colour is the register?": (0.1, doc)})
    ok = admin_client.patch(f"/api/examples/{qid}", json={"question": "What has to be recorded after a near miss?"}).json()
    assert ok["saved"] is True and ok["question"]["question"] == "What has to be recorded after a near miss?" and ok["verified"] is True
    warn = admin_client.patch(f"/api/examples/{qid}", json={"question": "What colour is the register?"}).json()
    assert warn["saved"] is False and "not verified" in warn["warning"]
    assert storage().examples.get(qid)["question"] == "What has to be recorded after a near miss?"          # nothing changed yet
    forced = admin_client.patch(f"/api/examples/{qid}", json={"question": "What colour is the register?", "save_anyway": True}).json()
    assert forced["saved"] is True and forced["verified"] is False and storage().examples.get(qid)["verified"] is False
    edits = audit_events("EXAMPLE_EDITED")
    assert len(edits) == 2 and edits[-1]["details"]["before"] == "What must be recorded?"
    assert admin_client.patch("/api/examples/99999", json={"active": False}).status_code == 404
    assert admin_client.patch(f"/api/examples/{qid}", json={}).status_code == 422


def test_hiding_and_showing_a_question_changes_what_users_see(index_text, db, admin_client, user_client, audit_events):
    doc = fill(index_text, db, questions=("What must be recorded?",))
    qid = storage().examples.questions_of(doc)[0]["id"]
    assert [q["text"] for q in user_client.get("/api/examples/welcome").json()["questions"]] == ["What must be recorded?"]
    assert admin_client.patch(f"/api/examples/{qid}", json={"active": False}).json()["question"]["active"] is False
    assert user_client.get("/api/examples/welcome").json()["questions"] == []                                  # hidden: never displayed
    assert admin_client.get("/api/examples").json()["documents"][0]["questions"][0]["active"] is False         # but still listed for the admin
    assert admin_client.patch(f"/api/examples/{qid}", json={"active": True}).json()["question"]["active"] is True
    assert len(user_client.get("/api/examples/welcome").json()["questions"]) == 1
    assert len(audit_events("EXAMPLE_HIDDEN")) == 1 and len(audit_events("EXAMPLE_SHOWN")) == 1


def test_removing_a_question_is_logged_and_remembered(index_text, db, admin_client, audit_events):
    doc = fill(index_text, db)
    first = admin_client.get("/api/examples").json()["documents"][0]["questions"][0]
    assert admin_client.delete(f"/api/examples/{first['id']}").json() == {"deleted": True}
    assert [q["text"] for q in storage().examples.active_for_welcome()] == ["Who needs a permit?"]
    assert storage().examples.removed_questions(doc) == [first["question"]]
    event, = audit_events("EXAMPLE_REMOVED")
    assert event["details"]["question"] == first["question"] and event["details"]["doc_id"] == doc and event["details"]["file_name"] == "manual.txt"
    assert admin_client.delete(f"/api/examples/{first['id']}").status_code == 404


def test_replace_removes_only_that_question_and_writes_one_new_verified_one(index_text, db, fake_llm, admin_client, audit_events, monkeypatch):
    doc = fill(index_text, db, questions=("What must be recorded?", "Who needs a permit?", "Where is the register kept?"))
    storage().examples.add(doc, "Who is the officer of the watch?", "manual", True, 0.9)
    target = storage().examples.questions_of(doc)[0]
    fake_llm.say("What does the standby person do?\nWho needs a permit?")                                # the second one already exists
    fake_search(monkeypatch, {"What does the standby person do?": (0.88, doc)})
    got = admin_client.post(f"/api/examples/{target['id']}/replace").json()
    assert got["replaced"] is True and got["question"]["question"] == "What does the standby person do?" and got["question"]["source"] == "auto"
    texts = [q["question"] for q in storage().examples.questions_of(doc)]
    assert target["question"] not in texts and "What does the standby person do?" in texts and len(texts) == 4        # one out, one in
    assert {"Who needs a permit?", "Where is the register kept?", "Who is the officer of the watch?"} <= set(texts)    # the others are untouched
    assert storage().examples.removed_questions(doc) == [target["question"]]
    prompt = fake_llm.calls[0]["messages"][-1]["content"]
    assert target["question"] in prompt and "Who needs a permit?" in prompt                              # it is told what exists and what was removed
    event, = audit_events("EXAMPLE_REPLACED")
    assert event["success"] is True and event["details"]["new_question"] == "What does the standby person do?"


def test_replace_without_a_good_new_question_only_removes_and_says_so(index_text, db, fake_llm, admin_client, audit_events, monkeypatch):
    doc = fill(index_text, db)
    target = storage().examples.questions_of(doc)[0]
    fake_llm.say("What is the colour of the register?\nWhat is the weather like today?")
    fake_search(monkeypatch, {})                                                                          # nothing is verified
    got = admin_client.post(f"/api/examples/{target['id']}/replace").json()
    assert got["replaced"] is False and "only removed" in got["message"]
    assert target["question"] not in [q["question"] for q in storage().examples.questions_of(doc)]
    assert storage().examples.removed_questions(doc) == [target["question"]]
    assert audit_events("EXAMPLE_REPLACED")[0]["success"] is False


def test_a_manual_or_general_question_cannot_be_replaced(index_text, db, admin_client):
    doc = fill(index_text, db, questions=("Who is the officer of the watch?",), source="manual")
    general = storage().examples.add(None, "A general question about safety?", "manual", True, 0.9)
    manual = storage().examples.questions_of(doc)[0]["id"]
    assert admin_client.post(f"/api/examples/{manual}/replace").status_code == 422
    assert admin_client.post(f"/api/examples/{general}/replace").status_code == 422
    assert admin_client.post("/api/examples/99999/replace").status_code == 404
    assert storage().examples.get(manual) is not None


def test_the_build_button_queues_documents_without_automatic_questions(index_text, db, admin_client, monkeypatch):
    fill(index_text, db, "done.txt")
    fill(index_text, db, "only_manual.txt", ("A manual question here?",), source="manual")
    index_text("todo.txt", TEXT)
    queued = []
    monkeypatch.setattr(service, "schedule", lambda doc_id: queued.append(doc_id) or True)
    assert admin_client.post("/api/examples/build").json() == {"queued": 2}
    assert sorted(queued) == sorted(db.documents()[n]["doc_id"] for n in ("todo.txt", "only_manual.txt"))
    monkeypatch.setattr(settings, "examples_enabled", False)
    assert admin_client.post("/api/examples/build").status_code == 409


# ------------------------------------------------------------------------------------------ delete cascade

def test_deleting_a_document_deletes_its_questions_and_its_removed_list(index_text, db, admin_client):
    doc = fill(index_text, db)
    fill(index_text, db, "keep.txt", ("What stays here?",))
    storage().examples.add(None, "A general question about safety?", "manual", True, 0.9)
    storage().examples.delete(storage().examples.questions_of(doc)[0]["id"])
    assert db.count("example_questions") == 3 and db.count("example_removed") == 1
    assert admin_client.delete(f"/api/documents/{doc}").json()["deleted"] is True
    assert db.count("example_questions") == 2 and db.count("example_removed") == 0
    assert {q["text"] for q in storage().examples.active_for_welcome()} == {"What stays here?", "A general question about safety?"}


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


# ---------------------------------------------------------------------------------------- F10c: better automatic questions

@pytest.mark.parametrize("question", [
    "The fire watch stays for one hour after hot work.", "What must be recorded after a near miss", "What is hot work? Who allows it?",
    "What does PM207 require for spills?", "Which form is used for AB12C incidents?",
])
def test_a_statement_or_an_unexplained_code_is_rejected(question):
    assert service.wording_problem(question)


@pytest.mark.parametrize("question", [
    "What does ISO 45001 require for audits?", "Which limit does NFPA-704 give for flammable liquids?",
    "What does PBR-138 B say about permits?", "How much H2S is dangerous?", "What are the 2026 safety targets?",
])
def test_known_standards_hyphenated_references_and_plain_numbers_are_fine(question):
    assert service.wording_problem(question) is None


def test_a_code_from_the_documents_own_name_is_fine():
    assert service.wording_problem("What does SF210 cover?") is not None
    assert service.wording_problem("What does SF210 cover?", "SF210 Fire Rules.pdf") is None


def test_yes_no_questions_are_recognised_and_limited_to_a_third():
    assert service.is_yes_no("Must a permit be signed?") and service.is_yes_no("does the fire watch stay?")
    assert not service.is_yes_no("What must be signed?") and not service.is_yes_no("How long is a permit valid?")
    assert [service.yes_no_limit(n) for n in (3, 4, 6, 15)] == [1, 2, 2, 5]


def test_the_pool_keeps_at_most_a_third_yes_no_questions(index_text, db, fake_llm, monkeypatch):
    doc = doc_of(index_text, db)
    questions = ["Must a permit be signed before entry?", "Is a standby person always needed?", "Can the permit be extended by phone?",
                 "What must be recorded after a near miss?", "Who needs a permit before confined space entry?", "Where must the standby person stand?"]
    fake_llm.say("\n".join(questions))
    fake_search(monkeypatch, {q: (0.9, doc) for q in questions})
    monkeypatch.setattr(service.settings, "examples_min_per_doc", 3)
    result = service.generate_for_document(doc)
    kept = [k["question"] for k in result.kept]
    assert len(kept) == 3 and sum(map(service.is_yes_no, kept)) <= 1


def test_the_best_candidates_are_kept_not_the_first_ones(index_text, db, fake_llm, monkeypatch):
    doc = doc_of(index_text, db)
    first = "What is written about walking on the site?"
    best = ["What must be recorded after a near miss?", "Who needs a permit before confined space entry?", "Where must the standby person stand?"]
    fake_llm.say("\n".join([first, *best]))
    scores = {first: (0.62, doc), best[0]: (0.95, doc), best[1]: (0.92, doc), best[2]: (0.9, doc)}
    fake_search(monkeypatch, scores)
    result = service.generate_for_document(doc)
    assert {k["question"] for k in result.kept} == set(best)


def test_an_edited_automatic_question_is_protected_like_a_manual_one(index_text, db, fake_llm, admin_client, monkeypatch):
    doc = fill(index_text, db)
    qid = storage().examples.questions_of(doc)[0]["id"]
    fake_search(monkeypatch, {"What has to be recorded after a near miss?": (0.9, doc)})
    assert admin_client.patch(f"/api/examples/{qid}", json={"question": "What has to be recorded after a near miss?"}).json()["saved"]
    assert storage().examples.get(qid)["source"] == "manual"
    fake_llm.say("Who needs a permit before confined space entry?\nWhere must the standby person stand?\nWhat must be worn in the tank?")
    fake_search(monkeypatch, {q: (0.9, doc) for q in ("Who needs a permit before confined space entry?", "Where must the standby person stand?",
                                                      "What must be worn in the tank?")})
    service.generate_for_document(doc)
    assert "What has to be recorded after a near miss?" in [q["question"] for q in storage().examples.questions_of(doc)]
