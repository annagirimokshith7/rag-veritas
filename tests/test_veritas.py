"""Unit tests for the pure-Python core: claims, verdicts, metrics, render.

No model downloads required. Run:  python -m pytest tests/ -q
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from veritas.data.halueval import VeritasExample
from veritas.explain.render import highlight_answer, render_report
from veritas.metrics.baselines import lexical_overlap
from veritas.metrics.veritas_metrics import evaluate_answer_level, evaluate_claim_level
from veritas.pipeline import PipelineConfig, VeritasPipeline
from veritas.verify.claims import decompose_claims
from veritas.verify.nli import NLIVerifier
from veritas.verify.verdicts import (
    ClaimVerdict,
    VERDICT_REFUTED,
    VERDICT_SUPPORTED,
    VERDICT_UNVERIFIABLE,
    aggregate_answer_score,
    assign_verdicts,
)


class StubVerifier(NLIVerifier):
    """Deterministic stub: claims containing 'paris' are fully supported,
    claims containing 'tokyo' are fully refuted, everything else neutral."""

    def verify_claims(self, claims, evidences):
        out = []
        for claim in claims:
            low = claim.lower()
            if "paris" in low:
                out.append({"support": 0.97, "refute": 0.01, "neutral": 0.02})
            elif "tokyo" in low:
                out.append({"support": 0.01, "refute": 0.95, "neutral": 0.04})
            else:
                out.append({"support": 0.10, "refute": 0.10, "neutral": 0.80})
        return out


def test_atomic_decomposition():
    text = "The Eiffel Tower is in Paris, and it was built in 1889. However, it is made of iron."
    claims = decompose_claims(text, strategy="atomic")
    assert len(claims) >= 3
    assert all(c.strip() for c in claims)


def test_sentence_decomposition():
    claims = decompose_claims("One sentence here. Another one there.", strategy="sentence")
    assert claims == ["One sentence here.", "Another one there."]


def test_verdict_assignment_and_scoring():
    claims = ["The tower is in Paris.", "The capital is Tokyo.", "The tower is tall."]
    scores = StubVerifier().verify_claims(claims, ["Paris evidence"])
    verdicts = assign_verdicts(claims, scores, ["Paris evidence"])
    assert verdicts[0].verdict == VERDICT_SUPPORTED
    assert verdicts[1].verdict == VERDICT_REFUTED
    assert verdicts[2].verdict == VERDICT_UNVERIFIABLE
    score, flagged = aggregate_answer_score(verdicts, flag_threshold=0.5)
    # (0 + 1 + 0.5) / 3 = 0.5 -> flagged
    assert abs(score - 0.5) < 1e-9
    assert flagged is True


def test_aggregate_empty():
    score, flagged = aggregate_answer_score([], flag_threshold=0.5)
    assert score == 0.0 and flagged is False


def test_lexical_overlap():
    overlap = lexical_overlap("Paris is the capital of France.", ["Paris is France's capital city."])
    assert overlap > 0.5
    assert lexical_overlap("zzz qqq", ["unrelated text"]) == 0.0


def test_pipeline_with_stub_verifier():
    config = PipelineConfig(baseline_metrics=("lexical_overlap",))
    pipeline = VeritasPipeline(config)
    pipeline.verifier = StubVerifier()
    example = VeritasExample(
        uid="t1",
        question="Where is the Eiffel Tower?",
        answer="The Eiffel Tower is in Paris. The Eiffel Tower is in Tokyo.",
        evidences=["The Eiffel Tower is located in Paris, France."],
        hallucination_label=1.0,
    )
    report, baselines = pipeline.process_example(example)
    assert report.flagged is True
    assert report.hallucination_score > 0
    assert "lexical_overlap" in baselines


def test_answer_level_metrics():
    reports = [
        type("R", (), {"flagged": True, "hallucination_score": 0.8, "claim_verdicts": [], "uid": "a"}),
        type("R", (), {"flagged": False, "hallucination_score": 0.1, "claim_verdicts": [], "uid": "b"}),
    ]
    examples = [
        VeritasExample(uid="a", question="q", answer="x", evidences=[], hallucination_label=1.0),
        VeritasExample(uid="b", question="q", answer="y", evidences=[], hallucination_label=0.0),
    ]
    metrics = evaluate_answer_level(reports, examples)
    assert metrics["tp"] == 1 and metrics["tn"] == 1 and metrics["f1"] == 1.0


def test_claim_level_metrics():
    verdict = ClaimVerdict(claim="The city is Tokyo.", verdict=VERDICT_REFUTED, support=0.0, refute=0.9)
    report = type("R", (), {"claim_verdicts": [verdict], "uid": "c"})
    example = VeritasExample(
        uid="c", question="q", answer="The city is Tokyo.",
        evidences=[], hallucination_label=1.0,
        span_labels=[("The city is Tokyo.", True)],
    )
    metrics = evaluate_claim_level([report], [example])
    assert metrics["tp"] == 1 and metrics["f1"] == 1.0


def test_render_report():
    verdict = ClaimVerdict(claim="Paris claim", verdict=VERDICT_SUPPORTED, support=0.9, refute=0.05,
                           best_evidence_index=0, best_evidence_text="Paris evidence passage")
    report = type("R", (), {
        "uid": "d", "question": "q?", "answer": "Paris claim",
        "hallucination_score": 0.0, "flagged": False, "claim_verdicts": [verdict],
    })
    text = render_report(report)
    assert "SUPPORTED" in text and "Paris evidence passage" in text
    highlighted = highlight_answer(report)
    assert "[OK]" in highlighted
