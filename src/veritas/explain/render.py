"""Explainability: render per-claim verdicts with evidence spans.

Every detection decision is human-readable by construction: the report shows
each atomic claim, its verdict, NLI scores and the exact supporting passage.
"""

from __future__ import annotations

from ..verify.verdicts import AnswerReport

_EMOJI = {
    "supported": "SUPPORTED",
    "partially supported": "PARTIAL",
    "refuted": "REFUTED",
    "unverifiable": "UNVERIFIABLE",
}


def render_report(report: AnswerReport, max_evidence_chars: int = 300) -> str:
    lines = [
        f"Question : {report.question}",
        f"Answer   : {report.answer}",
        f"Veritas hallucination score: {report.hallucination_score:.3f} "
        f"({'FLAGGED' if report.flagged else 'OK'})",
        "-" * 72,
    ]
    for i, v in enumerate(report.claim_verdicts, 1):
        lines.append(f"[{i}] ({_EMOJI[v.verdict]}, support={v.support:.2f}, refute={v.refute:.2f}) {v.claim}")
        if v.best_evidence_text:
            snippet = v.best_evidence_text[:max_evidence_chars]
            lines.append(f"    evidence: {snippet}{'...' if len(v.best_evidence_text) > max_evidence_chars else ''}")
    return "\n".join(lines)


def highlight_answer(report: AnswerReport) -> str:
    """Return the answer with verdict markers inline, for demo UIs."""
    text = report.answer
    for v in report.claim_verdicts:
        if v.claim in text:
            marker = {"supported": "[OK]", "partially supported": "[~]", "refuted": "[!!]", "unverifiable": "[?]"}[v.verdict]
            text = text.replace(v.claim, f"{marker} {v.claim}", 1)
    return text
