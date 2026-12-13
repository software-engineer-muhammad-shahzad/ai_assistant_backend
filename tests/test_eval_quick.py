"""The quick subset of the evaluation: the --quick filter, the set's quick questions and the compare guard."""
from __future__ import annotations

from backend.eval import config, metrics
from backend.eval.retrieval import load_set


def run(quick=None, version="dev-v7", ids=(1, 2)):
    meta = {"set_version": version} if quick is None else {"set_version": version, "quick": quick}
    return {"run": meta, "questions": [{"id": i} for i in ids]}


def test_the_quick_filter_keeps_only_marked_questions():
    rows = [{"id": 1, "quick": True}, {"id": 2}, {"id": 3, "quick": False}]
    assert [q["id"] for q in metrics.quick_only(rows)] == [1]


def test_quick_must_be_true_or_false():
    row = {"id": 1, "question": "q", "lang": "en", "answerable": False, "expected": [], "quick": "yes"}
    assert any("quick" in p for p in metrics.validate_set([row]))


def test_a_quick_run_is_never_compared_with_a_full_run():
    assert "FULL" in metrics.not_comparable_runs(run(), "dev-v7", True, [1, 2])              # old baselines are full runs
    assert "QUICK" in metrics.not_comparable_runs(run(quick=True), "dev-v7", False, [1, 2])
    assert metrics.not_comparable_runs(run(), "dev-v7", False, [1]) is None                   # full runs: as before
    assert metrics.not_comparable_runs(run(quick=True), "dev-v7", True, [2, 1]) is None
    assert "changed" in metrics.not_comparable_runs(run(quick=True), "dev-v7", True, [1, 3])
    assert "dev-v6" in metrics.not_comparable_runs(run(quick=True, version="dev-v6"), "dev-v7", True, [1, 2])


def test_the_real_set_has_a_quick_subset_that_covers_every_kind():
    _, rows = load_set(config.DEFAULT_SET)
    quick = metrics.quick_only(rows)
    count = lambda category: sum(1 for q in quick if q["category"] == category and "variant" not in q)
    assert len(quick) == 15
    assert [count(c) for c in ("fact", "multi_doc", "scanned", "followup", "unanswerable", "unanswerable_tricky")] == [2, 2, 2, 2, 1, 2]
    assert sorted(q["variant"] for q in quick if "variant" in q) == ["reworded", "reworded", "typo", "typo"]
    assert {q["lang"] for q in quick if q["category"] == "followup"} == {"en", "ur"}
    assert sum(q["lang"] in ("ur", "mixed") for q in quick) >= 3 and sum(bool(q.get("must_not_contain")) for q in quick) >= 2
