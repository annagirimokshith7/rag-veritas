"""Fact-check verdict semantics: conflicting evidence is never fully supported."""

from veritas.verify.verdicts import (
    VERDICT_PARTIAL,
    VERDICT_REFUTED,
    VERDICT_SUPPORTED,
    VERDICT_UNVERIFIABLE,
    aggregate_answer_score,
    assign_verdicts,
)


def test_conflicting_evidence_is_disputed_not_supported():
    scores = [{"support": 1.0, "refute": 0.95}]
    verdicts = assign_verdicts(["claim"], scores, ["passage"])
    assert verdicts[0].verdict == VERDICT_PARTIAL


def test_strong_contradiction_with_weak_support_is_refuted():
    scores = [{"support": 0.2, "refute": 0.9, "best_refute_idx": 1}]
    verdicts = assign_verdicts(["claim"], scores, ["a", "b"])
    assert verdicts[0].verdict == VERDICT_REFUTED
    assert verdicts[0].best_evidence_text == "b"


def test_pure_support_stays_supported():
    scores = [{"support": 0.95, "refute": 0.05, "best_support_idx": 0}]
    verdicts = assign_verdicts(["claim"], scores, ["a"])
    assert verdicts[0].verdict == VERDICT_SUPPORTED


def test_medium_support_is_partial():
    scores = [{"support": 0.4, "refute": 0.1}]
    verdicts = assign_verdicts(["claim"], scores, ["a"])
    assert verdicts[0].verdict == VERDICT_PARTIAL


def test_low_support_is_unverifiable():
    scores = [{"support": 0.1, "refute": 0.05}]
    verdicts = assign_verdicts(["claim"], scores, ["a"])
    assert verdicts[0].verdict == VERDICT_UNVERIFIABLE


def test_disputed_claims_score_higher_than_clean_answers():
    disputed = aggregate_answer_score(
        assign_verdicts(["c"], [{"support": 1.0, "refute": 0.9}], ["e"]), 0.5
    )
    clean = aggregate_answer_score(
        assign_verdicts(["c"], [{"support": 0.95, "refute": 0.05}], ["e"]), 0.5
    )
    assert disputed[0] > clean[0]
    assert clean[0] == 0.0
