"""The "Search in" selection: exactly where the chatbot searches. Access checks, one allowed-document filter for the vector
and the keyword search, defaults, saving and restoring, nothing selected, whole-document requests for one or many documents,
the records database (not connected yet), suggestions from the words (never applied by themselves) and the selectable lists."""
from __future__ import annotations

import json
from datetime import timedelta

import pytest

from backend.core.timeutil import utcnow
from backend.features.chat import docqa, records, scopes, sources as source_selection
from backend.storage import storage
from fakes import text_vector

CERT = ("Calibration certificate CAL-GD-2026-0457. Serial number GD4-77213. Calibrated on 10 October 2026. "
        "Next calibration due 10 January 2027. All 4 sensors PASS. Technician Kamran Aziz. ") * 2
NOISE = "The safety handbook says hearing protection is required where noise exceeds 85 decibels. " * 3
POLICY = "Noise policy: workers must wear ear defenders in noisy areas of the plant. " * 3
SECRET = "Calibration certificate private to e1002. Next calibration due 1 March 2030. " * 2
CALIBRATION_Q = "Calibration certificate next calibration due"

ALL = {"mode": "all", "doc_ids": []}
NONE = {"mode": "none", "doc_ids": []}


def chosen(ids):
    return {"mode": "selected", "doc_ids": list(ids)}


def sel(knowledge=ALL, my=ALL, records=False):
    return {"knowledge": knowledge, "my_uploads": my, "records": records}


def ask(client, message, sources=None, **extra):
    body = {"message": message, **extra}
    if sources is not None:
        body["sources"] = sources
    r = client.post("/api/chat", json=body)
    assert r.status_code == 200, r.text
    return [json.loads(line) for line in r.text.splitlines() if line.strip()]


def kind(events, name):
    return [e for e in events if e["type"] == name]


def text_of(events):
    final = kind(events, "final_answer")
    return final[0]["text"] if final else "".join(e["text"] for e in kind(events, "token"))


def shown_files(events):
    return {s["file_name"] for s in kind(events, "sources")[0]["sources"]}


@pytest.fixture
def world(index_text, user_client, db):
    """Two knowledge documents, e1001's own upload, and e1002's private upload. Returns {name: doc_id}."""
    index_text("noise_handbook.txt", NOISE)
    index_text("noise_policy.txt", POLICY)
    index_text("gas_cert.txt", CERT, owner="e1001")
    index_text("secret_of_e1002.txt", SECRET, owner="e1002")
    return {name: row["doc_id"] for name, row in db.documents().items()}


# ------------------------------------------------------------------ the selection decides where the search happens

def test_a_new_chat_searches_the_knowledge_base_and_my_documents(user_client, world, fake_llm):
    fake_llm.say("fine")
    events = ask(user_client, "hearing protection where noise exceeds decibels")
    scope = kind(events, "scope")[0]
    assert scope["selection"] == sel() and scope["label"] == "Policies / SOPs / Regulations / Directives + My documents" and scope["suggestion"] is None
    sid = kind(events, "session")[0]["session_id"]
    assert user_client.get(f"/api/chats/{sid}").json()["sources"] == sel()               # saved with the chat


def test_only_my_documents_selected_searches_only_that_file(user_client, world, fake_llm):
    fake_llm.say("Due 10 January 2027.")
    events = ask(user_client, "When is the next calibration due?", sel(NONE, chosen([world["gas_cert.txt"]])))
    assert kind(events, "scope")[0]["label"] == "My documents: gas_cert.txt"
    assert shown_files(events) == {"gas_cert.txt"} and text_of(events) == "Due 10 January 2027."


def test_only_the_knowledge_base_selected_never_uses_my_documents(user_client, world, fake_llm):
    fake_llm.say("from the base")
    events = ask(user_client, "hearing protection where noise exceeds decibels calibration certificate", sel(ALL, NONE))
    assert kind(events, "scope")[0]["label"] == "Policies / SOPs / Regulations / Directives"
    assert shown_files(events) <= {"noise_handbook.txt", "noise_policy.txt"} and "gas_cert" not in json.dumps(events)
    missing = ask(user_client, CALIBRATION_Q + " serial number GD4-77213", sel(ALL, NONE))
    assert text_of(missing) == "The policies, SOPs, regulations and directives do not mention this."               # the own file is outside the selection


def test_one_knowledge_document_and_one_own_document(user_client, world, fake_llm):
    fake_llm.say("from both")
    selection = sel(chosen([world["noise_handbook.txt"]]), chosen([world["gas_cert.txt"]]))
    events = ask(user_client, "noise exceeds decibels and calibration certificate next calibration due", selection)
    assert kind(events, "scope")[0]["label"] == "Policies / SOPs / Regulations / Directives: noise_handbook.txt + My documents: gas_cert.txt"
    assert shown_files(events) <= {"noise_handbook.txt", "gas_cert.txt"}
    only_policy = ask(user_client, "Noise policy ear defenders", sel(chosen([world["noise_handbook.txt"]]), NONE))
    assert "noise_policy.txt" not in json.dumps(kind(only_policy, "sources"))


def test_the_words_never_change_the_selection(user_client, world, fake_llm):
    fake_llm.say("ok")
    selection = sel(ALL, NONE)
    events = ask(user_client, "Search my uploaded documents for the calibration due date", selection)
    assert kind(events, "scope")[0]["selection"] == selection and "gas_cert" not in json.dumps(kind(events, "sources"))


# ------------------------------------------------------------------ access checks

@pytest.mark.parametrize("make", [
    lambda w: sel(NONE, chosen([w["secret_of_e1002.txt"]])),                                   # another user's upload
    lambda w: sel(chosen([w["gas_cert.txt"]]), NONE),                                          # an upload given as knowledge
    lambda w: sel(NONE, chosen([w["noise_handbook.txt"]])),                                    # knowledge given as my document
    lambda w: sel(NONE, chosen([999999])),                                                     # no such document
    lambda w: sel(NONE, chosen([w["gas_cert.txt"], w["secret_of_e1002.txt"]])),                # one bad id spoils the list
])
def test_documents_that_may_not_be_searched_are_refused_with_one_message(user_client, world, fake_llm, db, make):
    r = user_client.post("/api/chat", json={"message": "anything", "sources": make(world)})
    assert r.status_code == 422 and r.json()["detail"] == source_selection.NOT_AVAILABLE
    assert db.count("pt_chat_sessions") == 0 and fake_llm.calls == []                            # no chat, no model, no search


def test_a_document_that_is_not_ready_or_has_expired_cannot_be_selected(user_client, world, db):
    mine = world["gas_cert.txt"]
    db.execute("UPDATE pt_documents SET status = 'PROCESSING' WHERE doc_id = :d", {"d": mine})
    assert user_client.post("/api/chat", json={"message": "x", "sources": sel(NONE, chosen([mine]))}).status_code == 422
    db.execute("UPDATE pt_documents SET status = 'READY', expires_at = :t WHERE doc_id = :d", {"t": utcnow() - timedelta(days=1), "d": mine})
    assert user_client.post("/api/chat", json={"message": "x", "sources": sel(NONE, chosen([mine]))}).status_code == 422
    db.execute("UPDATE pt_documents SET status = 'FAILED' WHERE doc_id = :d", {"d": world["noise_policy.txt"]})
    assert user_client.post("/api/chat", json={"message": "x", "sources": sel(chosen([world["noise_policy.txt"]]), NONE)}).status_code == 422


def test_a_selection_is_checked_on_every_request_and_in_the_saved_chat(user_client, world, fake_llm, db):
    fake_llm.say("ok")
    sid = kind(ask(user_client, CALIBRATION_Q, sel(NONE, chosen([world["gas_cert.txt"]]))), "session")[0]["session_id"]
    db.execute("UPDATE pt_documents SET expires_at = :t WHERE doc_id = :d", {"t": utcnow() - timedelta(days=1), "d": world["gas_cert.txt"]})
    again = user_client.post("/api/chat", json={"message": "and now?", "session_id": sid})      # the saved selection is checked too
    assert again.status_code == 422
    reopened = user_client.get(f"/api/chats/{sid}").json()
    assert reopened["sources"]["my_uploads"] == NONE and reopened["sources_dropped"] == 1      # the gone document is dropped


def test_too_many_documents_in_one_selection_are_refused(user_client):
    assert user_client.post("/api/chat", json={"message": "x", "sources": sel(chosen(range(1, 502)), NONE)}).status_code == 422


def test_nothing_selected_is_refused(user_client, world, db):
    for selection in (sel(NONE, NONE), sel(chosen([]), chosen([]))):
        r = user_client.post("/api/chat", json={"message": "x", "sources": selection})
        assert r.status_code == 422 and r.json()["detail"] == "Select at least one source."
    assert db.count("pt_chat_sessions") == 0


# ------------------------------------------------------------------ one filter for the vector and the keyword search

def vectors(text):
    from array import array
    return array("f", text_vector(text))


def names_of(rows):
    return {r["file_name"] for r in rows}


def test_the_allowed_documents_filter_applies_to_the_vector_and_the_keyword_search(world):
    chunks = storage().chunks
    question = "noise ear defenders hearing protection calibration certificate"
    everything = {"noise_handbook.txt", "noise_policy.txt", "gas_cert.txt"}
    for search in (lambda scope: chunks.vector_search(vectors(question), 50, "e1001", scope),
                   lambda scope: chunks.keyword_search(question, 50, "e1001", scope)):
        assert names_of(search(None)) == everything or names_of(search(None)) <= everything
        assert "secret_of_e1002.txt" not in names_of(search(None))                              # never another user's file
        assert names_of(search({"knowledge": [world["noise_policy.txt"]], "uploads": None})) <= {"noise_policy.txt"}
        assert names_of(search({"knowledge": None, "uploads": [world["gas_cert.txt"]]})) <= {"gas_cert.txt"}
        assert names_of(search({"knowledge": None, "uploads": None})) == set()                  # nothing allowed = nothing found
        assert names_of(search({"knowledge": "all", "uploads": None})) <= {"noise_handbook.txt", "noise_policy.txt"}
        assert names_of(search({"knowledge": None, "uploads": [world["secret_of_e1002.txt"]]})) == set()   # not e1001's
    assert names_of(chunks.vector_search(vectors("calibration"), 50, None, {"knowledge": None, "uploads": "all"})) == set()


def test_the_selection_is_what_the_search_receives(user_client, world, fake_llm, monkeypatch):
    seen = []
    from backend.features.search import selection as selection_module
    real = selection_module.search_by_mode
    monkeypatch.setattr(selection_module, "search_by_mode", lambda *a, **k: seen.append(a[-1]) or real(*a, **k))
    fake_llm.say("ok")
    ask(user_client, "noise", sel(chosen([world["noise_policy.txt"]]), NONE))
    assert seen == [{"knowledge": [world["noise_policy.txt"]], "uploads": None}]


# ------------------------------------------------------------------ not found

def test_the_answer_names_the_sources_when_they_do_not_contain_it(user_client, world, fake_llm):
    gone = "zzqq xxyy wwvv"
    assert text_of(ask(user_client, gone, sel(ALL, ALL))) == "I could not find this in the approved documents."
    assert text_of(ask(user_client, gone, sel(ALL, NONE))) == "The policies, SOPs, regulations and directives do not mention this."
    assert text_of(ask(user_client, gone, sel(NONE, ALL))) == "Your uploaded documents do not mention this."
    assert text_of(ask(user_client, gone, sel(chosen([world["noise_policy.txt"]]), ALL))) == "The selected documents do not mention this."
    assert fake_llm.calls == []
    # ONE selected document is always handed to the model, which says (naming the topic) that the document does not mention it
    fake_llm.say("This document does not mention zzqq.")
    assert text_of(ask(user_client, gone, sel(NONE, chosen([world["gas_cert.txt"]])))) == "This document does not mention zzqq."


def test_the_model_is_told_to_say_so_in_the_words_of_the_selection(user_client, world, fake_llm):
    fake_llm.say("This document does not mention an HSE manager.", "The selected documents do not mention a manager.")
    ask(user_client, "What is the HSE manager's name?", sel(NONE, chosen([world["gas_cert.txt"]])))
    single = fake_llm.calls[-1]["messages"][0]["content"]
    assert "This document does not mention" in single and "gas_cert.txt" in single and "approved documents" not in single
    ask(user_client, "Noise policy ear defenders and calibration certificate next calibration due",
        sel(chosen([world["noise_policy.txt"]]), chosen([world["gas_cert.txt"]])))
    assert "The selected documents do not mention" in fake_llm.calls[-1]["messages"][0]["content"]
    assert fake_llm.calls[-1]["messages"][0]["content"].count("gas_cert.txt") == 0


# ------------------------------------------------------------------ saved with the chat and each message, restored

def test_the_selection_is_saved_with_the_chat_and_each_message_and_restored(user_client, world, fake_llm):
    fake_llm.say("a", "b")
    selection = sel(chosen([world["noise_handbook.txt"]]), NONE)
    sid = kind(ask(user_client, "noise exceeds decibels", selection), "session")[0]["session_id"]
    chat = user_client.get(f"/api/chats/{sid}").json()
    assert chat["sources"] == selection and chat["sources_dropped"] == 0
    assert [m["searched_in"] for m in chat["messages"]] == ["Policies / SOPs / Regulations / Directives: noise_handbook.txt"] * 2
    assert chat["messages"][0]["search_in"]["knowledge"] == chosen([world["noise_handbook.txt"]])
    second = ask(user_client, "noise exceeds decibels again", session_id=sid)                  # no sources sent: the chat's own
    assert kind(second, "scope")[0]["selection"] == selection and shown_files(second) == {"noise_handbook.txt"}
    other = ask(user_client, "calibration certificate next calibration due", sel(NONE, ALL), session_id=sid)
    labels = [m["searched_in"] for m in user_client.get(f"/api/chats/{sid}").json()["messages"]]
    assert labels[-1] == "My documents" and labels[0] == "Policies / SOPs / Regulations / Directives: noise_handbook.txt"   # each message keeps its own
    assert user_client.get(f"/api/chats/{sid}").json()["sources"] == sel(NONE, ALL) and other


def test_the_selection_can_be_saved_without_asking(user_client, world, fake_llm):
    fake_llm.say("ok")
    sid = kind(ask(user_client, "noise", sel(ALL, ALL)), "session")[0]["session_id"]
    selection = sel(NONE, chosen([world["gas_cert.txt"]]))
    assert user_client.put(f"/api/chats/{sid}/sources", json=selection).json() == {"sources": selection}
    assert user_client.get(f"/api/chats/{sid}").json()["sources"] == selection
    assert user_client.put(f"/api/chats/{sid}/sources", json=sel(NONE, chosen([world["secret_of_e1002.txt"]]))).status_code == 422
    assert user_client.put("/api/chats/999999/sources", json=selection).status_code == 404
    assert user_client.put(f"/api/chats/{sid}/sources", json=sel(NONE, NONE)).status_code == 200      # may be empty (the page blocks Send)


def test_the_audit_log_still_refers_to_the_question(user_client, world, fake_llm, audit_events):
    fake_llm.say("ok")
    ask(user_client, "hearing protection where noise exceeds decibels", sel(ALL, NONE))
    details = audit_events("CHAT_QUESTION")[0]["details"]
    assert isinstance(details["session_id"], int) and isinstance(details["message_id"], int)
    assert "question" in details and details["question_length"] > 0


# ------------------------------------------------------------------ whole-document requests

@pytest.mark.parametrize("task,needle", [("summary", "5 to 8 plain sentences"), ("key_points", "### "),
                                         ("key_facts", "| Fact | Value | Page |"), ("quotes", "WORD FOR WORD")])
def test_each_format_works_when_exactly_one_document_is_selected(user_client, world, fake_llm, task, needle):
    fake_llm.say("the result")
    events = ask(user_client, "do it", sel(NONE, chosen([world["gas_cert.txt"]])), task=task)
    call = fake_llm.calls[-1]["messages"]
    assert needle in call[0]["content"] and "CAL-GD-2026-0457" in call[1]["content"] and "[Page 1]" in call[1]["content"]
    assert text_of(events) == "the result" and kind(events, "scope")[0]["task"] == task
    assert kind(events, "sources")[0]["sources"][0]["whole_document"] is True and kind(events, "followups") == []


def test_the_key_facts_prompt_forbids_inventing_values(user_client, world, fake_llm):
    fake_llm.say("| Fact | Value | Page |")
    ask(user_client, "Extract key facts", sel(NONE, chosen([world["gas_cert.txt"]])))
    rules = fake_llm.calls[-1]["messages"][0]["content"]
    assert "EXACTLY" in rules and "NEVER invent" in rules and "serial" in rules


def test_several_documents_are_summarized_one_by_one_with_headings(user_client, world, fake_llm):
    fake_llm.say("summary of the handbook", "summary of the certificate")
    selection = sel(chosen([world["noise_handbook.txt"]]), chosen([world["gas_cert.txt"]]))
    events = ask(user_client, "Summarize", selection)
    text = text_of(events)
    assert text.index("## noise_handbook.txt") < text.index("summary of the handbook") < text.index("## gas_cert.txt") < text.index("summary of the certificate")
    assert len(fake_llm.calls) == 2 and "Calibration certificate" not in fake_llm.calls[0]["messages"][1]["content"]
    assert {s["file_name"] for s in kind(events, "sources")[0]["sources"]} == {"noise_handbook.txt", "gas_cert.txt"}


def test_with_all_documents_selected_a_summary_word_is_just_a_normal_question(user_client, world, fake_llm):
    fake_llm.say("an answer")
    events = ask(user_client, "Summarize hearing protection where noise exceeds decibels", sel(ALL, ALL))
    assert kind(events, "scope")[0]["task"] is None and "5 to 8" not in fake_llm.calls[-1]["messages"][0]["content"]
    assert "[Page" not in fake_llm.calls[-1]["messages"][1]["content"]                       # chunks, not the whole document


def test_too_many_documents_for_a_summary(user_client, world, fake_llm, index_text, db):
    for n in range(6):
        index_text(f"doc{n}.txt", f"Document number {n} about forklifts. " * 5, owner="e1001")
    ids = [d["doc_id"] for name, d in db.documents().items() if name.startswith("doc")]
    events = ask(user_client, "Summarize", sel(NONE, chosen(ids)))
    assert "up to 5" in text_of(events) and fake_llm.calls == []


def test_a_long_document_is_read_in_parts_with_progress(user_client, index_text, db, fake_llm, monkeypatch):
    monkeypatch.setattr(docqa.settings, "doc_full_text_max_chars", 2000)
    index_text("long.txt", " ".join(f"Sentence number {i} about calibration of sensor {i}." for i in range(300)), owner="e1001")
    fake_llm.say(*[lambda m: "final answer" if "Results for the parts" in m[1]["content"] else "notes"] * 30)
    events = ask(user_client, "key facts", sel(NONE, chosen([db.documents()["long.txt"]["doc_id"]])), task="key_facts")
    progress = [e["message"] for e in kind(events, "progress")]
    assert progress[0].startswith("Reading page 1 of") and progress[-1] == "Putting the answer together…" and text_of(events) == "final answer"


def test_the_overlap_between_chunks_is_removed():
    assert docqa.merge_overlap("one two three four five six seven eight nine ten", "five six seven eight nine ten eleven", 100) == " eleven"
    assert docqa.merge_overlap("abc", "xyz", 50) == "xyz" and len(docqa.split_parts([(1, "a" * 5000)], 2000)) == 3


# ------------------------------------------------------------------ the records database

def test_the_records_database_is_not_connected_yet(user_client, world, fake_llm, db):
    only = ask(user_client, "How many open work orders?", sel(NONE, NONE, records=True))
    assert text_of(only) == "The database records are not connected yet." and fake_llm.calls == []
    assert kind(only, "scope")[0]["label"] == "Database records" and db.count("pt_chat_sessions") == 1
    fake_llm.say("Due 10 January 2027.")
    with_docs = ask(user_client, CALIBRATION_Q, sel(NONE, chosen([world["gas_cert.txt"]]), records=True))
    assert text_of(with_docs).startswith("The database records are not connected yet.\n\n") and text_of(with_docs).endswith("Due 10 January 2027.")
    assert shown_files(with_docs) == {"gas_cert.txt"}


def test_the_records_hook_returns_a_table_shown_with_the_document_answer(user_client, world, fake_llm, monkeypatch):
    monkeypatch.setattr(records.settings, "records_enabled", True)
    table = {"title": "Open work orders", "columns": [{"key": "id", "label": "Order"}], "rows": [{"id": 7}]}
    monkeypatch.setattr(records, "query_catalog", lambda question, user: table)
    fake_llm.say("from the document")
    events = ask(user_client, CALIBRATION_Q, sel(NONE, chosen([world["gas_cert.txt"]]), records=True))
    assert kind(events, "table")[0]["rows"] == [{"id": 7}] and text_of(events) == "from the document"
    monkeypatch.setattr(records, "query_catalog", lambda question, user: None)
    assert "No query in the records catalog" in text_of(ask(user_client, "open orders", sel(NONE, NONE, records=True)))


def test_records_default_is_off_and_the_field_is_accepted(user_client, world, fake_llm):
    from backend.core.config import settings
    assert settings.records_enabled is False
    fake_llm.say("ok")
    assert kind(ask(user_client, "noise", {"knowledge": ALL, "my_uploads": ALL}), "scope")[0]["selection"]["records"] is False


# ------------------------------------------------------------------ the words only suggest

def test_the_words_can_suggest_a_selection_but_never_apply_it(user_client, world, fake_llm):
    fake_llm.say("ok")
    from backend.features.chat import history
    user_client.post("/api/chat", json={"message": "hi", "sources": sel(NONE, chosen([world["gas_cert.txt"]]))})
    events = ask(user_client, "What is the technician in this document?", sel(ALL, ALL), attached_file_name="gas_cert.txt")
    scope = kind(events, "scope")[0]
    assert scope["selection"] == sel(ALL, ALL) and scope["label"] == "Policies / SOPs / Regulations / Directives + My documents"      # unchanged
    assert scope["suggestion"] == {"message": "Search only “gas_cert.txt”?", "sources": sel(NONE, chosen([world["gas_cert.txt"]]))}
    assert history is not None


def test_suggestions_for_my_documents_and_the_knowledge_base(user_client, world, fake_llm):
    fake_llm.say("one", "two", "three")
    mine = kind(ask(user_client, "Search my uploaded documents for the due date", sel(ALL, ALL)), "scope")[0]["suggestion"]
    assert mine["message"] == "Search only My documents?" and mine["sources"] == sel(NONE, ALL)
    base = kind(ask(user_client, "What does the safety handbook say about noise?", sel(ALL, ALL)), "scope")[0]["suggestion"]
    assert base["message"] == "Search only Policies / SOPs / Regulations / Directives?" and base["sources"] == sel(ALL, NONE)
    already = ask(user_client, "What does the safety handbook say about noise?", sel(ALL, NONE))
    assert kind(already, "scope")[0]["suggestion"] is None                                       # the selection already fits
    assert kind(ask(user_client, "hearing protection decibels", sel(ALL, ALL)), "scope")[0]["suggestion"] is None


@pytest.mark.parametrize("question,expected", [
    ("What is in this document?", scopes.THIS_DOC), ("اس فائل کا خلاصہ", scopes.THIS_DOC),
    ("Search my uploaded documents", scopes.MY_UPLOADS), ("میری فائلیں", scopes.MY_UPLOADS),
    ("What does the handbook say?", scopes.KNOWLEDGE), ("پالیسی کیا ہے", scopes.KNOWLEDGE),
    ("How do I wear a harness?", None)])
def test_the_word_lists_recognise_english_and_urdu(question, expected):
    assert scopes.words_about(question, has_document=False) == expected


def test_the_word_it_counts_only_with_a_document_and_without_other_words():
    assert scopes.words_about("When is it due?", True) == scopes.THIS_DOC and scopes.words_about("When is it due?", False) is None
    assert scopes.words_about("Does the knowledge base mention it?", True) == scopes.KNOWLEDGE


def test_the_word_lists_come_from_the_config_file():
    assert scopes.WORDS_FILE.name == "scope_words.json" and "this document" in scopes.WORDS["this_doc"]


# ------------------------------------------------------------------ the lists in the "Search in" panel

def test_the_knowledge_list_has_only_ready_knowledge_documents_with_search_and_paging(user_client, index_text, db):
    for n in range(7):
        index_text(f"manual_{n}.txt", f"Manual number {n} about forklifts. " * 4)
    index_text("gas_cert.txt", CERT, owner="e1001")
    db.execute("UPDATE pt_documents SET status = 'FAILED' WHERE file_name = 'manual_6.txt'")
    page = user_client.get("/api/chat/sources/knowledge?page=1&page_size=3").json()
    assert page["total"] == 6 and [i["file_name"] for i in page["items"]] == ["manual_0.txt", "manual_1.txt", "manual_2.txt"]
    assert [i["file_name"] for i in user_client.get("/api/chat/sources/knowledge?page=2&page_size=3").json()["items"]] == ["manual_3.txt", "manual_4.txt", "manual_5.txt"]
    found = user_client.get("/api/chat/sources/knowledge?q=MANUAL_4").json()
    assert [i["file_name"] for i in found["items"]] == ["manual_4.txt"] and found["total"] == 1
    assert user_client.get("/api/chat/sources/knowledge?q=%25").json()["total"] == 0              # % and _ are plain characters
    assert "gas_cert.txt" not in str(user_client.get("/api/chat/sources/knowledge?page_size=100").json())


def test_the_my_documents_list_has_only_my_ready_not_expired_uploads(user_client, make_user, login, index_text, db):
    soon = utcnow() + timedelta(days=3)
    index_text("mine_tab.txt", CERT, owner="e1001", expires_at=soon)
    index_text("mine_chat.txt", CERT + "x", owner="e1001", expires_at=soon)
    index_text("mine_old.txt", CERT + "y", owner="e1001")
    index_text("mine_failed.txt", CERT + "z", owner="e1001")
    index_text("theirs.txt", SECRET, owner="e1002")
    index_text("base.txt", NOISE)
    db.execute("UPDATE pt_documents SET origin = 'CHAT' WHERE file_name = 'mine_chat.txt'")
    db.execute("UPDATE pt_documents SET expires_at = :t WHERE file_name = 'mine_old.txt'", {"t": utcnow() - timedelta(days=1)})
    db.execute("UPDATE pt_documents SET status = 'FAILED' WHERE file_name = 'mine_failed.txt'")
    items = user_client.get("/api/chat/sources/my-documents").json()["items"]
    assert {i["file_name"]: i["origin"] for i in items} == {"mine_chat.txt": "CHAT", "mine_tab.txt": "UPLOADS"}
    assert all(i["expires_at"].endswith("Z") for i in items)
    assert user_client.get("/api/chat/sources/my-documents?q=chat").json()["total"] == 1
    other = login(make_user("e1002"))
    assert [i["file_name"] for i in other.get("/api/chat/sources/my-documents").json()["items"]] == ["theirs.txt"]


def test_the_lists_need_a_login(anon):
    assert anon.get("/api/chat/sources/knowledge").status_code == 401 and anon.get("/api/chat/sources/my-documents").status_code == 401
