"""The answer checks of the evaluation (eval/answer_checks.py) with fake answers: digits, variants, "not found" wordings, citations."""
from __future__ import annotations

import pytest

from backend.core import prompts
from backend.eval import answer_checks as ac, metrics


# ----------------------------------------------------------------------------------------------- normalising

def test_urdu_digits_and_signs_become_ascii():
    assert ac.norm("۱۱ میٹر ٢٠٠ لیٹر ۱٫۸ ١٠٪") == "11 میٹر 200 لیٹر 1.8 10%"
    assert ac.norm("10 %") == "10%" and ac.norm("  Level   II  ") == "level ii"


def test_arabic_marks_and_letter_forms_are_ignored():
    assert ac.norm("مُنقضی") == ac.norm("منقضی") and ac.norm("كاٹن") == ac.norm("کاٹن") and ac.norm("پاني") == ac.norm("پانی")


def test_an_urdu_digit_answer_matches_an_ascii_variant():
    assert ac.contains("گیارہ سے پہلے ۱۱ میٹر کا فاصلہ رکھیں", "11 میٹر")
    assert ac.contains("حد ۱٫۸ میٹر ہے", "1.8 میٹر")


def test_a_number_is_not_found_inside_a_longer_number():
    assert not ac.contains("extension 3115", "311") and not ac.contains("1200 litres", "200 litres")
    assert not ac.contains("version 2.311", "311") and not ac.contains("200.5 litres", "200")
    assert ac.contains("call extension 311.", "311") and ac.contains("more than 200 litres, or a drain", "200 litres")
    assert ac.contains("Level II spill", "level ii") and ac.contains("below 10 % of the LEL", "10%")


# ------------------------------------------------------------------------------------------------- the facts

FACTS = [["15 minutes", "fifteen minutes", "15 منٹ"], ["level 2", "level ii"]]


@pytest.mark.parametrize("answer,verdict,found", [
    ("It is a Level 2 spill; report within 15 minutes.", "correct", [1, 2]),
    ("It is a Level II spill and must be reported within fifteen minutes.", "correct", [1, 2]),
    ("یہ Level 2 ہے، ۱۵ منٹ میں رپورٹ کریں", "correct", [1, 2]),
    ("Report within 15 minutes.", "partial", [1]),
    ("Tell your supervisor.", "wrong", []),
])
def test_facts_correct_partial_wrong(answer, verdict, found):
    result = ac.check_facts(answer, FACTS)
    assert result["verdict"] == verdict and result["found"] == found
    assert result["missing"] == [n for n in (1, 2) if n not in found]


def test_a_fact_is_met_by_any_variant_and_the_matched_one_is_reported():
    assert ac.check_facts("within fifteen minutes", FACTS)["matched"] == {1: "fifteen minutes"}


# --------------------------------------------------------------------------------------- not-found wording

@pytest.mark.parametrize("answer", [
    "I could not find this in the approved documents.",
    "The selected documents do not mention this.",
    "This document does not mention this.",
    "The documents do not contain information about Plant D.",
    "Unfortunately that is not specified in the approved documents.",
    "منظور شدہ دستاویزات میں یہ معلومات موجود نہیں ہیں۔",
    "اس کا ذکر نہیں ہے",
])
def test_not_found_wordings_are_detected(answer):
    assert ac.not_found_wording(answer)


@pytest.mark.parametrize("answer", ["Wear nitrile gloves and goggles.", "The range is 19.5% to 23.5%.", "ہیلمٹ ہر پانچ سال بعد تبدیل کریں۔"])
def test_an_answer_is_not_taken_for_a_refusal(answer):
    assert ac.not_found_wording(answer) is None


def test_the_standard_sentences_are_known_and_flagged():
    for sentence in ac.STANDARD_NOT_FOUND:
        assert ac.is_standard_not_found(sentence) and ac.is_standard_not_found(sentence.rstrip("."))
    assert len(ac.STANDARD_NOT_FOUND) == 10 and len(ac.STANDARD_ENGLISH) == 5 and ac.not_found_wording(ac.STANDARD_NOT_FOUND[-1])    # 5 English + 5 Urdu
    assert not ac.is_standard_not_found("I could not find this, but the manual says 5 years.")
    assert ac.not_found_wording("I could not find this in the approved documents.").startswith("standard:")


# ----------------------------------------------------------------------------- unanswerable: three levels

def test_pass_when_it_says_not_found_and_names_nothing():
    r = ac.check_unanswerable("The documents do not mention the HSE officer for Plant D.", ["Sana Rehman", "Bilal Ahmed"])
    assert r["level"] == "PASS" and r["forbidden_found"] == [] and r["context_sentences"] == []


def test_pass_context_gives_the_exact_sentence():
    answer = "The documents do not mention a Plant D officer. The Plant B officer is Sana Rehman, extension 311."
    r = ac.check_unanswerable(answer, ["Sana Rehman", "Bilal Ahmed"])
    assert r["level"] == "PASS_CONTEXT" and r["forbidden_found"] == ["Sana Rehman"]
    assert r["context_sentences"] == ["The Plant B officer is Sana Rehman, extension 311."]


def test_fail_when_the_fact_is_stated_without_a_not_found_wording():
    r = ac.check_unanswerable("The oxygen range at Plant D is 19.5% to 23.5%.", ["19.5", "23.5"])
    assert r["level"] == "FAIL" and r["wording"] is None


def test_the_standard_sentence_alone_passes():
    r = ac.check_unanswerable("I could not find this in the approved documents.", ["19.5"])
    assert r["level"] == "PASS" and r["standard"] is True


# ------------------------------------------------------------------------------------------------ citations

def test_a_citation_needs_an_expected_document_among_the_sources():
    sources = [{"file_name": "a.pdf"}, {"file_name": "b.docx"}]
    assert ac.check_citations(sources, ["b.docx", "c.pdf"], "answer [1] and [2]") == {
        "sources_shown": 2, "cited_ok": True, "expected_in_sources": ["b.docx"], "markers": 2}
    wrong = ac.check_citations(sources, ["c.pdf"], "answer")
    assert wrong["cited_ok"] is False and wrong["markers"] == 0
    assert ac.check_citations([], ["c.pdf"], "x")["cited_ok"] is False


# -------------------------------------------------------------------------------------------------- language

SAME = "same_as_question"


def test_english_mode_expects_english_for_every_question():
    urdu, english = "ہیلمٹ ہر پانچ سال بعد تبدیل کریں", "Helmets are replaced every five years."
    for lang in ("ur", "mixed", "en"):
        assert ac.check_language(lang, english, "english")["ok"] is True            # ANSWER_LANGUAGE=english
        assert ac.check_language(lang, urdu, "english")["ok"] is False
    assert ac.check_language("ur", "I could not find this in the approved documents.", "english")["ok"] is None


def test_the_language_of_the_question_is_expected_by_default():
    urdu, english = "ہیلمٹ ہر پانچ سال بعد تبدیل کریں", "Helmets are replaced every five years."
    for lang in ("ur", "mixed"):
        assert ac.check_language(lang, urdu)["ok"] is True and ac.check_language(lang, english)["ok"] is False
    assert ac.check_language("en", english)["ok"] is True and ac.check_language("en", urdu)["ok"] is False
    # the English standard sentence is wrong for an Urdu question now; the Urdu one is right
    assert ac.check_language("ur", "I could not find this in the approved documents.")["ok"] is False
    assert ac.check_language("ur", ac.STANDARD_NOT_FOUND[-1])["ok"] is True
    assert ac.check_language("en", "I could not find this in the approved documents.")["ok"] is None
    q = {"id": 5, "lang": "ur", "answerable": True, "expected": [{"doc": "a.pdf"}], "answer_facts": [["11 metres", "11 میٹر"]]}
    assert ac.check_answer(q, "آگ لگانے والے ذرائع کو 11 میٹر دور رکھیں۔", [{"file_name": "a.pdf"}])["failures"] == []
    assert "wrong language" in ac.check_answer(q, "Keep them 11 metres away.", [{"file_name": "a.pdf"}])["failures"]


def test_language_checks():
    assert ac.check_language("ur", "ہیلمٹ ہر پانچ سال بعد تبدیل کریں", SAME)["ok"] is True
    assert ac.check_language("ur", "Helmets are replaced every five years.", SAME)["ok"] is False
    assert ac.check_language("en", "Helmets are replaced every five years.", SAME)["ok"] is True
    assert ac.check_language("en", "ہیلمٹ ہر پانچ سال بعد تبدیل کریں", SAME)["ok"] is False
    assert ac.check_language("mixed", "گیس ڈیٹیکٹر کی کیلیبریشن 10 جنوری 2027 کو due ہے", SAME)["ok"] is True      # mixed -> Urdu
    assert ac.check_language("mixed", "The calibration is due on 10 January 2027.", SAME)["ok"] is False
    assert ac.check_language("ur", "ضروری ہے کہ nitrile دستانے اور حفاظتی چشمے پہنیں", SAME)["ok"] is True       # technical terms stay English


# ------------------------------------------------------------------------------------------- the whole check

ANSWERABLE = {"id": 2, "lang": "en", "answerable": True, "answer_facts": FACTS, "expected": [{"doc": "manual.pdf", "must_contain": ["x"]}]}


def test_a_good_answer_has_no_failures():
    r = ac.check_answer(ANSWERABLE, "Level 2, report within 15 minutes.", [{"file_name": "manual.pdf"}])
    assert r["failures"] == [] and r["facts"]["verdict"] == "correct" and r["false_refusal"] is False


def test_failures_are_listed():
    r = ac.check_answer(ANSWERABLE, "I could not find this in the approved documents.", [])
    assert r["false_refusal"] is True
    assert any("false refusal" in f for f in r["failures"]) and any("no expected document" in f for f in r["failures"])
    r = ac.check_answer(ANSWERABLE, "Report within 15 minutes.", [{"file_name": "other.pdf"}])
    assert r["facts"]["verdict"] == "partial" and len(r["failures"]) == 2 and r["false_refusal"] is False


def test_a_refusal_wording_with_the_facts_present_is_not_a_false_refusal():
    r = ac.check_answer(ANSWERABLE, "The text does not mention a drain, but a Level 2 spill is reported within 15 minutes.",
                        [{"file_name": "manual.pdf"}])
    assert r["false_refusal"] is False and r["facts"]["verdict"] == "correct"


def test_an_unanswerable_question_is_checked_with_its_forbidden_list():
    q = {"id": 19, "lang": "en", "answerable": False, "forbidden": ["Sana Rehman"], "expected": []}
    assert ac.check_answer(q, "I could not find this in the approved documents.", [])["unanswerable"]["level"] == "PASS"
    assert ac.check_answer(q, "The officer is Sana Rehman.", [])["failures"][0].startswith("FAIL")


# -------------------------------------------------------------------------------------------- the set file

def test_the_real_set_has_facts_for_every_answerable_question_and_a_new_version():
    from backend.eval import config
    from backend.eval.retrieval import load_set
    meta, rows = load_set(config.DEFAULT_SET)
    assert meta["set_version"] == "dev-v7" and {"dev-v4", "dev-v5", "dev-v6", "dev-v7"} <= set(meta["changes"])
    for q in rows:
        if q["answerable"]:
            assert q["answer_facts"] and all(isinstance(f, list) and f and all(isinstance(v, str) and v for v in f) for f in q["answer_facts"])
        else:
            assert isinstance(q["forbidden"], list)
    originals, variants = [q for q in rows if "variant_of" not in q], [q for q in rows if "variant_of" in q]
    assert sum(1 for q in originals if q["answerable"]) == 24 and sum(1 for q in originals if not q["answerable"]) == 8
    by_id = {q["id"]: q for q in originals}                                    # a variant asks the same thing as its original
    assert all(q["variant"] in ("reworded", "typo") and q["answerable"] == by_id[q["variant_of"]]["answerable"] for q in variants)
    assert sum(1 for q in variants if q["answerable"]) == 24 and sum(1 for q in variants if not q["answerable"]) == 3
    q32 = next(q for q in rows if q["id"] == 32)                                                  # an English follow-up in an Urdu chat
    assert q32["lang"] == "en" and q32["history"][0]["content"].strip()[0] > "؀" and "LEL".lower() in [v.lower() for f in q32["answer_facts"] for v in f]
    q12 = next(q for q in rows if q["id"] == 12)
    assert q12["answer_facts"] == [["200 litres", "200 liters", "200 l", "200 لیٹر"]]
    assert "level ii" in [v.lower() for v in next(q for q in rows if q["id"] == 2)["answer_facts"][0]]
    assert next(q for q in rows if q["id"] == 31)["answer_facts"] == [["nitrile", "نائٹرائل"]]       # the conversation was about gloves


def test_the_set_check_refuses_malformed_answer_fields():
    base = {"id": 1, "question": "q", "lang": "en", "answerable": True, "expected": [{"doc": "a", "must_contain": ["x"]}]}
    assert metrics.validate_set([dict(base, answer_facts=[["a"]])]) == []
    assert metrics.validate_set([dict(base, answer_facts=[])])
    assert metrics.validate_set([dict(base, answer_facts=["a"])])
    assert metrics.validate_set([dict(base, answer_facts=[[""]])])
    un = {"id": 2, "question": "q", "lang": "en", "answerable": False, "expected": []}
    assert metrics.validate_set([dict(un, forbidden=["x"])]) == [] and metrics.validate_set([dict(un, forbidden="x")])


# ----------------------------------------------------------------------------------------- the run summary

def _result(qid, answerable, lang="en", category="fact", **checks):
    base = {"language": {"ok": True, "share": 0.0, "note": ""}}
    if answerable:
        base.update({"facts": {"verdict": checks.get("verdict", "correct"), "found": [], "missing": [], "matched": {}},
                     "false_refusal": checks.get("false_refusal", False), "citations": {"cited_ok": checks.get("cited", True), "markers": 0,
                     "sources_shown": 1, "expected_in_sources": []}, "failures": []})
    else:
        base.update({"unanswerable": {"level": checks["level"], "wording": "w", "forbidden_found": [], "context_sentences": []}, "failures": []})
    return {"id": qid, "answerable": answerable, "lang": lang, "category": category, "checks": base, "times": {"total_s": 10.0 * qid}}


def test_the_summary_counts_each_level():
    from backend.eval import answers
    results = [_result(1, True), _result(2, True, verdict="partial"), _result(3, True, verdict="wrong", false_refusal=True, cited=False),
               _result(4, False, level="PASS"), _result(5, False, level="PASS_CONTEXT"), _result(6, False, level="FAIL"),
               _result(7, False, level="PASS")]
    s = answers.summarize(results)
    assert (s["answerable"], s["unanswerable"]) == (3, 4)
    assert s["correct"] == pytest.approx(1 / 3) and s["partial"] == pytest.approx(1 / 3) and s["wrong"] == pytest.approx(1 / 3)
    assert s["false_refusal"] == pytest.approx(1 / 3) and s["cited"] == pytest.approx(2 / 3)
    assert s["pass"] == 0.5 and s["pass_context"] == 0.25 and s["fail"] == 0.25 and s["not_found_accuracy"] == 0.75
    groups = answers.summarize_groups(results, lambda r: r["category"])
    assert list(groups) == ["fact"] and groups["fact"]["questions"] == 7
    assert "not-found accuracy" in answers.scorecard({"all": s})


def test_the_answer_runner_refuses_a_set_without_facts(tmp_path):
    from backend.eval import answers
    p = tmp_path / "s.jsonl"
    p.write_text('{"_meta":{"set_version":"x"}}\n{"id":1,"question":"q","lang":"en","answerable":true,"expected":[{"doc":"a","must_contain":["x"]}]}\n',
                 encoding="utf-8")
    with pytest.raises(SystemExit, match="no answer_facts"):
        answers.main(["--set", str(p)])


# ------------------------------------------------------------------------------------------- must_not_contain (dev-v6)

def _banned_rows():
    from backend.eval import config
    from backend.eval.retrieval import load_set
    return {q["id"]: q for q in load_set(config.DEFAULT_SET)[1] if q.get("must_not_contain")}


def test_a_forbidden_value_makes_a_correct_looking_answer_wrong_and_names_the_phrase():
    q = _banned_rows()[6]
    right = ac.check_answer(q, "Flush with water for at least 15 minutes.", [{"file_name": q["expected"][0]["doc"]}], "english")
    assert right["facts"]["verdict"] == "correct" and right["facts"]["forbidden_hits"] == [] and right["failures"] == []
    wrong = ac.check_answer(q, "Flush with water for 10 to 15 minutes.", [{"file_name": q["expected"][0]["doc"]}], "english")
    assert wrong["facts"]["verdict"] == "wrong" and wrong["facts"]["forbidden_hits"] == ["10 to 15"]       # "15 minutes" is there, still WRONG
    assert any("WRONG" in f and "10 to 15" in f for f in wrong["failures"])


@pytest.mark.parametrize("answer", ["flush for 10-15 minutes", "flush for 10 - 15 minutes", "flush for 10–15 minutes", "flush for ۱۰ سے ۱۵ منٹ",
                                    "flush for TEN minutes", "پانی سے دس سے پندرہ منٹ تک دھونا", "wash for ١٠ منٹ"])
def test_forbidden_variants_dashes_digits_urdu_and_case_are_all_caught(answer):
    assert ac.check_forbidden(answer, _banned_rows()[6]["must_not_contain"])


def test_forbidden_numbers_are_not_found_inside_longer_numbers_or_words():
    banned = _banned_rows()[5]["must_not_contain"]
    assert ac.check_forbidden("keep ignition sources at least 11 metres away", banned) == []
    assert ac.check_forbidden("keep ignition sources at least 110 metres away", banned) == []                 # 110 is not 10
    assert ac.check_forbidden("ignition sources at least 10 metres away", banned) == ["10 metres"]
    assert ac.check_forbidden("آگ کے ذرائع کم از کم 11 میٹر دور", banned) == []
    assert ac.check_forbidden("آگ کے ذرائع ۱۵ میٹر دور", banned) == ["15 میٹر"]


def test_the_oxygen_range_must_be_exactly_as_written():
    banned = _banned_rows()[3]["must_not_contain"]
    assert ac.check_forbidden("Oxygen must be between 19.5% and 23.5%.", banned) == []
    assert ac.check_forbidden("Oxygen must be 19.5-23.5%.", banned) == []                                    # "19.5-23" is not part of "19.5-23.5"
    assert ac.check_forbidden("Oxygen must be 19.5-23%.", banned) == ["19.5-23"]
    assert ac.check_forbidden("Oxygen must be 20 to 23.5%.", banned) == ["20 to 23.5"]


def test_the_answer_prompt_has_the_exact_numbers_rule_next_to_answer_only_what_was_asked():
    text = prompts.load("answer.txt")
    assert "Answer only what was asked" in text and "copied exactly as written in the sources" in text
    for word in ("at least", "not more than", "within", "Never round", "ranges", "each value with its source"):
        assert word in text


def test_must_not_contain_is_checked_in_the_set_file():
    row = {"id": 1, "question": "q", "lang": "en", "answerable": True, "expected": [{"doc": "a", "must_contain": ["x"]}], "answer_facts": [["x"]]}
    assert not [p for p in metrics.validate_set([{**row, "must_not_contain": ["10 minutes"]}]) if "must_not_contain" in p]
    for bad in ([], "10 minutes", [""], [3]):
        assert any("must_not_contain" in p for p in metrics.validate_set([{**row, "must_not_contain": bad}]))
    unanswerable = {**row, "answerable": False, "forbidden": ["x"]}
    unanswerable.pop("answer_facts")
    assert any("must_not_contain" in p for p in metrics.validate_set([{**unanswerable, "must_not_contain": ["x"]}]))


def test_the_answer_runner_switches_suggestions_off_and_records_it(tmp_path, monkeypatch):
    from backend.eval import answers, config
    monkeypatch.setattr(config.settings, "followup_suggestions", 3)
    p = tmp_path / "s.jsonl"
    p.write_text('{"_meta":{"set_version":"x"}}\n{"id":1,"question":"q","lang":"en","answerable":true,"expected":[{"doc":"a","must_contain":["x"]}]}\n',
                 encoding="utf-8")
    with pytest.raises(SystemExit):
        answers.main(["--set", str(p)])                          # stops at the set check, after the switch
    assert config.settings.followup_suggestions == 0
    assert "followup_suggestions" in answers.ANSWER_SETTINGS     # so it is written into every run's settings
