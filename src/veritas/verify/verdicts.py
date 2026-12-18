"""Verdict assignment and answer-level hallucination scoring."""

from __future__ import annotations

from dataclasses import dataclass, field

VERDICT_SUPPORTED = "supported"
VERDICT_REFUTED = "refuted"
VERDICT_UNVERIFIABLE = "unverifiable"
VERDICT_PARTIAL = "partially supported"


@dataclass
class ClaimVerdict:
    claim: str
    verdict: str
    support: float
    refute: float
    # Index of the evidence passage that most supports the claim (-1 if none).
    best_evidence_index: int = -1
    best_evidence_text: str = ""


@dataclass
class AnswerReport:
    """Explainable, per-claim audit of one generated answer."""

    uid: str
    question: str
    answer: str
    hallucination_score: float
    flagged: bool
    claim_verdicts: list[ClaimVerdict] = field(default_factory=list)


def assign_verdicts(
    claims: list[str],
    scores: list[dict[str, float]],
    evidences: list[str],
    support_threshold: float = 0.5,
    refute_threshold: float = 0.5,
    partial_threshold: float | None = None,
) -> list[ClaimVerdict]:
    partial_th = partial_threshold if partial_threshold is not None else support_threshold * 0.7
    verdicts: list[ClaimVerdict] = []
    for claim, score in zip(claims, scores):
        support, refute = score["support"], score["refute"]
        support_strong = support >= support_threshold
        refute_strong = refute >= refute_threshold
        if refute_strong and support_strong:
            # Conflicting evidence: one source supports the claim while another
            # contradicts it. Never fully supported — fact-check semantics.
            verdict = VERDICT_PARTIAL
        elif refute_strong:
            verdict = VERDICT_REFUTED
        elif support_strong:
            verdict = VERDICT_SUPPORTED
        elif support >= partial_th:
            verdict = VERDICT_PARTIAL
        else:
            verdict = VERDICT_UNVERIFIABLE
        best_idx = -1
        best_text = ""
        if evidences:
            if verdict == VERDICT_REFUTED and score.get("best_refute_idx", -1) >= 0:
                best_idx = int(score["best_refute_idx"])
            elif score.get("best_support_idx", -1) >= 0:
                best_idx = int(score["best_support_idx"])
            elif support > 0:
                best_idx = int(max(range(len(evidences)), key=lambda i: score["support"]))
            if 0 <= best_idx < len(evidences):
                best_text = evidences[best_idx]
            else:
                best_idx = -1
        verdicts.append(
            ClaimVerdict(
                claim=claim,
                verdict=verdict,
                support=float(support),
                refute=float(refute),
                best_evidence_index=best_idx,
                best_evidence_text=best_text,
            )
        )
    return verdicts


def aggregate_answer_score(
    verdicts: list[ClaimVerdict],
    flag_threshold: float = 0.5,
) -> tuple[float, bool]:
    """Answer-level hallucination score in [0, 1].

    score = (refuted + unverifiable claims) / total claims, with refuted
    claims weighted fully and unverifiable claims weighted 0.5 (suspicious
    but not contradicted). A score >= flag_threshold flags the answer.
    """
    if not verdicts:
        return 0.0, False
    weight = {
        VERDICT_SUPPORTED: 0.0,
        VERDICT_PARTIAL: 0.75,
        VERDICT_REFUTED: 1.0,
        VERDICT_UNVERIFIABLE: 0.5,
    }
    score = sum(weight[v.verdict] for v in verdicts) / len(verdicts)
    return float(score), bool(score >= flag_threshold)
