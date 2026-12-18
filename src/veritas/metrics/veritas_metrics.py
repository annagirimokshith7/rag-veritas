"""Veritas evaluation metrics at answer and claim level."""

from __future__ import annotations

from ..data.halueval import VeritasExample
from ..verify.verdicts import AnswerReport


def evaluate_answer_level(reports: list[AnswerReport], examples: list[VeritasExample]) -> dict[str, float]:
    """Answer-level hallucination detection metrics (Veritas score vs label)."""
    labels = [int(ex.hallucination_label == 1.0) for ex in examples]
    preds = [int(r.flagged) for r in reports]
    tp = sum(1 for p, y in zip(preds, labels) if p == 1 and y == 1)
    fp = sum(1 for p, y in zip(preds, labels) if p == 1 and y == 0)
    fn = sum(1 for p, y in zip(preds, labels) if p == 0 and y == 1)
    tn = sum(1 for p, y in zip(preds, labels) if p == 0 and y == 0)
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    accuracy = (tp + tn) / len(labels) if labels else 0.0
    return {
        "accuracy": accuracy,
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "tp": float(tp),
        "fp": float(fp),
        "fn": float(fn),
        "tn": float(tn),
        "n": float(len(labels)),
    }


def evaluate_claim_level(reports: list[AnswerReport], examples: list[VeritasExample]) -> dict[str, float]:
    """Claim-level evaluation against RAGTruth-style span annotations.

    A claim counts as a true-positive hallucination flag when its verdict is
    'refuted' (or 'unverifiable' when no evidence supports it) and it overlaps
    a ground-truth hallucinated span. Overlap is token-based.
    """
    tp = fp = fn = 0
    for report, example in zip(reports, examples):
        truth_spans = [text for text, is_hallucinated in example.span_labels if is_hallucinated]
        predicted_spans = [v.claim for v in report.claim_verdicts if v.verdict != "supported"]
        matched_truth = set()
        for pred in predicted_spans:
            best = _best_overlap(pred, truth_spans)
            if best is not None:
                tp += 1
                matched_truth.add(best)
            else:
                fp += 1
        fn += len(truth_spans) - len(matched_truth)
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return {"precision": precision, "recall": recall, "f1": f1, "tp": float(tp), "fp": float(fp), "fn": float(fn)}


def _best_overlap(claim: str, spans: list[str]) -> str | None:
    claim_tokens = set(claim.lower().split())
    best, best_score = None, 0.0
    for span in spans:
        span_tokens = set(span.lower().split())
        if not claim_tokens or not span_tokens:
            continue
        overlap = len(claim_tokens & span_tokens) / min(len(claim_tokens), len(span_tokens))
        if overlap > best_score:
            best, best_score = span, overlap
    return best if best_score >= 0.5 else None
