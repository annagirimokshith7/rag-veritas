"""Baseline answer-level metrics that the main paper says fail to detect
hallucinated content (fluency- and overlap-oriented scores).

These are computed for the same examples as Veritas so the benchmark can show,
side by side, where they disagree with ground truth and claim-level verdicts.
"""

from __future__ import annotations

import re

_WORD = re.compile(r"\w+")


def _tokens(text: str) -> set[str]:
    return set(_WORD.findall(text.lower()))


def lexical_overlap(answer: str, evidences: list[str]) -> float:
    """Fraction of answer tokens appearing in any evidence passage.

    A naive 'groundedness' heuristic: high overlap does not guarantee
    factuality (hallucinated answers can reuse many evidence tokens).
    """
    if not answer.strip() or not evidences:
        return 0.0
    answer_tokens = _tokens(answer)
    evidence_tokens = set()
    for passage in evidences:
        evidence_tokens |= _tokens(passage)
    if not answer_tokens:
        return 0.0
    return len(answer_tokens & evidence_tokens) / len(answer_tokens)


def rouge_l(answer: str, evidences: list[str]) -> float:
    """ROUGE-L F1 of the answer against the concatenated evidence."""
    try:
        from rouge_score import rouge_scorer
    except ImportError:
        return 0.0
    if not evidences:
        return 0.0
    scorer = rouge_scorer.RougeScorer(["rougeL"], use_stemmer=True)
    reference = "\n".join(evidences)
    return float(scorer.score(reference, answer)["rougeL"].fmeasure)


def compute_baselines(answer: str, evidences: list[str], baselines: list[str]) -> dict[str, float]:
    table = {
        "lexical_overlap": lambda: lexical_overlap(answer, evidences),
        "rouge_l": lambda: rouge_l(answer, evidences),
    }
    out: dict[str, float] = {}
    for name in baselines:
        if name in table:
            out[name] = float(table[name]())
    return out
