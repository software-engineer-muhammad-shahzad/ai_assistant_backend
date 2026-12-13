"""The number safety net: extraction, support by the sources, the gate, regenerate once, replace from the source."""
import time

import pytest

from backend.core.config import settings
from backend.features.chat import answer, language, number_guard, numbers

EYE = "Chemical splash in the eyes. Flush eyes with water for at least fifteen minutes. Get medical help."
EYE_PAGE = number_guard.Passage("safety_handbook.pdf", 10, EYE)


def found(text):
    return [(v.kind, v.value, v.unit, v.qualifier) for v in numbers.extract(text)]


def bad(sentence, source=EYE, question=""):
    return [v.label() for v in numbers.unsupported(sentence, numbers.extract(source), question)]


# ------------------------------------------------------------------ extraction

@pytest.mark.parametrize("text", [
    "Flush for 15 minutes.", "Flush for fifteen minutes.", "۱۵ منٹ تک دھوئیں۔", "١٥ منٹ دھوئیں۔", "پندرہ منٹ تک دھوئیں۔",
    "Use a 15-minute flush.", "15min",
])
def test_digits_and_words_give_the_same_value(text):
    assert [(v[1], v[2]) for v in found(text)] == [((15.0,), "minute")]


@pytest.mark.parametrize("text", [
    "Flush for 10 to 15 minutes.", "Flush for 10-15 minutes.", "Flush for 10 – 15 minutes.", "10 سے 15 منٹ تک دھوئیں۔",
    "دس سے پندرہ منٹ تک دھوئیں۔", "Flush for ten to fifteen minutes.", "Flush for between 10 and 15 minutes.",
    "10 minutes to 15 minutes",
])
def test_ranges(text):
    assert [v[:3] for v in found(text)] == [("range", (10.0, 15.0), "minute")]


@pytest.mark.parametrize("text, qualifier", [
    ("Flush for at least 15 minutes.", "at least"), ("Flush for a minimum of fifteen minutes.", "at least"),
    ("کم از کم 15 منٹ تک دھوئیں۔", "at least"), ("کم سے کم پندرہ منٹ", "at least"), ("15 minutes or more", "at least"),
    ("Report within 24 hours.", "not more than"), ("Not more than 8 hours.", "not more than"),
    ("Do not exceed 8 hours.", "not more than"), ("24 گھنٹے کے اندر رپورٹ کریں", "not more than"),
    ("زیادہ سے زیادہ 8 گھنٹے", "not more than"), ("more than 8 hours", "more than"), ("8 گھنٹے سے زیادہ", "more than"),
    ("below 19 percent", "less than"),
])
def test_qualifiers(text, qualifier):
    assert [v[3] for v in found(text)] == [qualifier]


def test_percent_temperature_time_of_day_and_dates():
    assert found("Oxygen below 19.5% and 30 °C.") == [("number", (19.5,), "percent", "less than"), ("number", (30.0,), "celsius", None)]
    assert found("Muster at 08:30.") == [("text", ("8:30",), None, None)]
    for text in ("Next due 10 January 2027.", "10 جنوری 2027 کو", "2027-01-10", "10/01/2027", "January 10, 2027"):
        assert [(v[0], v[1]) for v in found(text)] == [("date", (10, 1, 2027))], text


@pytest.mark.parametrize("text", [
    "Use cylinder PBR-138 B.", "Gas detector GD4-77213 is due.", "H2S and CO2 are gases.", "See chapter 4, page 12.",
    "Follow NFPA 70 rules.", "Section 3.2 applies.", "Step 2: close the valve.", "1. Stop.\n2) Report.",
    "Report it [1][2].", "There are three steps.", "تین اقسام ہیں", "One of the workers", "مدد دو", "نو آموز",
    "باب 4 دیکھیں", "Go to Tank 3.",
])
def test_names_codes_and_counts_are_not_values(text):
    assert found(text) == []


# ------------------------------------------------------------------ support

def test_the_source_value_with_its_qualifier_is_supported():
    assert bad("Flush for at least 15 minutes.") == []
    assert bad("کم از کم پندرہ منٹ تک پانی سے دھوئیں۔") == []


@pytest.mark.parametrize("sentence, label", [
    ("آنکھوں کو دس سے پندرہ منٹ تک دھوئیں۔", "10 to 15 minute"),
    ("Flush for 10 to 15 minutes.", "10 to 15 minute"),
    ("Flush for 15 minutes.", "15 minute"),                                     # the qualifier was dropped
    ("Flush within 15 minutes.", "not more than 15 minute"),
    ("Flush for at least 20 minutes.", "at least 20 minute"),
    ("Flush for at least 15 seconds.", "at least 15 second"),
])
def test_a_changed_number_range_unit_or_qualifier_is_not_supported(sentence, label):
    assert bad(sentence) == [label]


def test_a_range_is_supported_only_by_the_same_range():
    source = "Keep the room at 20-25 °C."
    assert bad("Keep it at 20 to 25 °C.", source) == []
    assert bad("Keep it at 25 °C.", source) == ["25 celsius"]


def test_a_number_from_the_question_may_be_repeated_unless_the_sources_give_that_unit():
    assert bad("For a 230 V shock, switch off the power.", question="What to do for a 230 V shock?") == []
    assert bad("Yes, flush for 10 minutes.", question="Is 10 minutes enough?") == ["10 minute"]


@pytest.mark.parametrize("source, sentence", [
    ("No hot work or other ignition source is allowed within 11 metres.", "ذرائع کو کم از کم 11 میٹر دور رکھیں۔"),
    ("Flammable gas must be below 10 percent of the LEL.", "گیس 10 فیصد LEL (Lower Explosive Limit) سے کم ہونی چاہیے۔"),
    ("Flammable gas must be below 10 percent of the LEL.", "اگر یہ 10 فیصد LEL سے تجاوز کرے تو داخلہ ممنوع ہے۔"),
    ("Protect workers above about 1.8 metres, or six feet.", "اونچائی 1.8 میٹر یا چھ فٹ سے اوپر ہو تو۔"),
    ("Toluene | Flammables cabinet | 170 | litres | 200 | OK", "زیادہ سے زیادہ مقدار 200 لیٹر ہے۔"),
    ("The permit is dated 14 Oct 2026.", "There is no record of a fire in 2026."),
])
def test_a_restatement_with_the_same_meaning_is_supported(source, sentence):
    assert [v.label() for v in numbers.unsupported(sentence, numbers.source_values(source))] == []


@pytest.mark.parametrize("source, sentence", [
    ("Report the injury within 24 hours.", "Report it after at least 24 hours."),
    ("Flush for at least 15 minutes.", "If splashed, flush for up to 15 minutes."),
    ("Flammable gas must be below 10 percent of the LEL.", "Entry needs more than 10 percent of the LEL."),
])
def test_a_reversed_limit_is_not_supported(source, sentence):
    assert numbers.unsupported(sentence, numbers.source_values(source))


def test_long_english_text_after_a_number_is_quick():
    started = time.perf_counter()
    numbers.extract("Flush for 15 minutes " + "uninterrupted continuous irrigation " * 20)
    assert time.perf_counter() - started < 1


# ------------------------------------------------------------------ the gate and the repair

def test_the_gate_holds_a_sentence_with_a_number_until_it_is_checked():
    gate = number_guard.Gate(number_guard.Sources([EYE_PAGE]))
    shown = "".join(gate.feed(p) for p in ["Wash the ", "eyes. ", "Flush for at least fif"])
    assert shown == "Wash the eyes. Flush for at least"                          # words go on until a number may begin
    out = gate.feed("teen minutes. ") + gate.finish()
    assert (shown + out).endswith("Flush for at least fifteen minutes. ") and not gate.blocked


def test_the_gate_releases_nothing_after_an_unsupported_number():
    gate = number_guard.Gate(number_guard.Sources([EYE_PAGE]))
    shown = gate.feed("Wash the eyes. Flush for ten minutes. Then rest. ") + gate.finish()
    assert shown.strip() == "Wash the eyes." and gate.blocked


def test_the_unsupported_sentence_is_replaced_by_the_source_sentence():
    sources = number_guard.Sources([EYE_PAGE], "What if a chemical gets in the eyes?")
    text, replaced, removed = number_guard.repair("Wash the eyes.\nFlush the eyes for ten minutes.", sources, language.ENGLISH, "nf")
    assert (replaced, removed) == (1, 0) and "ten minutes" not in text
    assert "“Flush eyes with water for at least fifteen minutes.” (safety_handbook.pdf, page 10)" in text


ROW = "A-2014 | Rizwan Hussain | Maintenance | 2025-08-04 00:00:00 | 2025-12-12 00:00:00"


@pytest.mark.parametrize("wanted, note", [
    (language.ENGLISH, "(The exact date is not stated in the documents; see the source.)"),
    (language.URDU, "(درست تاریخ دستاویزات میں درج نہیں ہے؛ حوالہ دیکھیں۔)"),
])
def test_a_table_row_is_never_quoted_the_sentence_is_dropped_with_one_line(wanted, note):
    sources = number_guard.Sources([number_guard.Passage("training_matrix.xlsx", 2, ROW)], "Is Rizwan Hussain's training valid?")
    answer_text = ("Completed on 2025-08-04.\nRizwan Hussain's training expired on 2026-08-03.\n"
                   "Rizwan Hussain's training ran out on 2026-02-03.\nIt is EXPIRED.")
    text, replaced, removed = number_guard.repair(answer_text, sources, wanted, "nf")
    assert text == f"Completed on 2025-08-04.\n{note}\nIt is EXPIRED." and (replaced, removed) == (0, 2)
    assert "|" not in text


def test_only_prose_is_readable():
    assert number_guard.readable("Flush eyes with water for at least fifteen minutes.")
    assert not number_guard.readable(ROW)
    assert not number_guard.readable("Toluene 108-88-3 170 litres 200 OK 2027-11-02")


def test_a_sentence_with_no_fitting_source_is_removed():
    sources = number_guard.Sources([EYE_PAGE], "eyes")
    assert number_guard.repair("Wear 4 helmets.", sources, language.ENGLISH, "nf") == ("nf", 0, 1)


# ------------------------------------------------------------------ in the answer

@pytest.fixture
def docs(index_text):
    index_text("eye.txt", "First aid near miss. " + EYE)


def run(question="eyes flush water chemical splash first aid"):
    return list(answer.stream_answer(question, []))


def shown_and_final(events):
    shown = "".join(e["text"] for e in events if e["type"] == "token")
    final = [e["text"] for e in events if e["type"] == "final_answer"]
    return shown, (final[-1] if final else shown)


def records(events):
    return [e["record"] for e in events if e["type"] == "number_check"]


def test_a_supported_answer_is_not_touched(docs, fake_llm):
    fake_llm.say("Flush the eyes for at least 15 minutes.")
    events = run()
    assert shown_and_final(events)[1] == "Flush the eyes for at least 15 minutes."
    assert records(events) == [] and len(fake_llm.calls) == 1


def test_a_wrong_number_is_never_shown_and_the_answer_is_written_once_more(docs, fake_llm, capsys):
    fake_llm.say("Flush for 10 to 15 minutes.", "Flush for at least 15 minutes.")
    events = run()
    shown, final = shown_and_final(events)
    assert "10" not in shown and final == "Flush for at least 15 minutes."
    assert records(events)[-1]["action"] == "regenerated" and records(events)[-1]["unsupported"] == ["10 to 15 minute"]
    assert len(fake_llm.calls) == 2 and "10 to 15 minute" in fake_llm.calls[1]["messages"][-1]["content"]
    assert fake_llm.calls[1]["options"]["temperature"] == 0 and fake_llm.calls[1]["options"]["seed"] == settings.answer_seed
    assert "NUMBER MISMATCH" in capsys.readouterr().out


def test_when_the_second_answer_is_wrong_too_the_source_sentence_is_shown(docs, fake_llm):
    fake_llm.say("Flush for 10 minutes.", "Flush for 12 minutes.")
    events = run()
    shown, final = shown_and_final(events)
    assert "10 minutes" not in shown + final and "12 minutes" not in final and len(fake_llm.calls) == 2
    assert "“Flush eyes with water for at least fifteen minutes.” (eye.txt, page 1)" in final
    assert records(events)[-1]["action"] == "replaced" and records(events)[-1]["replaced"] == 1


def test_a_failed_second_answer_falls_back_to_the_source_sentence(docs, fake_llm):
    fake_llm.say("Flush for 10 minutes.", ConnectionError("gone"))
    final = shown_and_final(run())[1]
    assert "10 minutes" not in final and "at least fifteen minutes" in final


def test_the_mismatch_is_saved_with_the_answer_and_not_sent(user_client, docs, fake_llm):
    fake_llm.say("Flush for 10 minutes.", "Flush for at least 15 minutes.")
    r = user_client.post("/api/chat", json={"message": "eyes flush water chemical splash first aid"})
    assert r.status_code == 200 and "number_check" not in r.text
    from backend.storage import postgres
    with postgres.chats.transaction() as conn:
        row = conn.execute("SELECT content, number_check FROM chat_messages WHERE role = 'assistant'").fetchone()
    assert row[0] == "Flush for at least 15 minutes." and row[1]["action"] == "regenerated"


def test_a_document_summary_is_checked_too(index_text, fake_llm):
    from backend.features.chat import sources as source_selection
    doc = {"doc_id": index_text("eye.txt", EYE).doc_id, "file_name": "eye.txt"}
    plan = source_selection.Plan(task="summary", files=[doc])
    fake_llm.say("Flush for 10 minutes.", "Flush for at least 15 minutes.")
    events = list(answer.stream_answer("summarise", [], plan=plan))
    assert shown_and_final(events)[1].endswith("Flush for at least 15 minutes.")


# ------------------------------------------------------------------ the language check

Q7 = "Gas detector GD4-77213 کی calibration کا اگلہ دورانیہ (Next calibration due) 10 جنوری 2027 ہے۔"


def test_an_urdu_sentence_full_of_english_terms_and_codes_is_urdu():
    assert language.arabic_share(Q7) < language.URDU_MIN
    assert language.is_urdu(Q7) and not language.mismatch(language.URDU, Q7)


def test_an_english_answer_is_still_a_mismatch():
    text = "The next calibration of gas detector GD4-77213 is due on 10 January 2027 (جنوری)."
    assert language.mismatch(language.URDU, text)
