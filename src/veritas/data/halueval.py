"""HaluEval dataset loader.

HaluEval provides (knowledge, question, right_answer, hallucinated_answer)
triples. We convert each row into a VeritasExample where the candidate answer
is either the right or the hallucinated answer and the evidence is the
provided knowledge passage (and optionally retrieved context).

Download locally with:
    python scripts/download_data.py --dataset halueval --out data/halueval.jsonl
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path


@dataclass
class VeritasExample:
    """A single evaluation unit passed through the Veritas pipeline."""

    uid: str
    question: str
    answer: str
    evidences: list[str] = field(default_factory=list)
    # Ground truth: 1.0 when the answer contains hallucinated content.
    hallucination_label: float | None = None
    # Optional fine-grained label used by RAGTruth-style datasets:
    # list of (claim_span, is_hallucinated) pairs, when available.
    span_labels: list[tuple[str, bool]] = field(default_factory=list)
    source: str = "halueval"


class HaluEvalLoader:
    """Load HaluEval QA split from a JSONL/JSON file into VeritasExamples."""

    def __init__(self, path: str | Path, include_right_answers: bool = True):
        self.path = Path(path)
        self.include_right_answers = include_right_answers

    def load(self) -> list[VeritasExample]:
        rows = self._read_rows(self.path)
        examples: list[VeritasExample] = []
        for i, row in enumerate(rows):
            knowledge = (row.get("knowledge") or "").strip()
            question = (row.get("question") or "").strip()
            right = (row.get("right_answer") or "").strip()
            hallucinated = (row.get("hallucinated_answer") or "").strip()
            evidences = [knowledge] if knowledge else []

            if hallucinated:
                examples.append(
                    VeritasExample(
                        uid=f"halueval-{i}-hall",
                        question=question,
                        answer=hallucinated,
                        evidences=evidences,
                        hallucination_label=1.0,
                    )
                )
            if self.include_right_answers and right:
                examples.append(
                    VeritasExample(
                        uid=f"halueval-{i}-right",
                        question=question,
                        answer=right,
                        evidences=evidences,
                        hallucination_label=0.0,
                    )
                )
        return examples

    @staticmethod
    def _read_rows(path: Path) -> list[dict]:
        text = path.read_text(encoding="utf-8")
        stripped = text.lstrip()
        if stripped.startswith("["):
            return json.loads(text)
        rows = []
        for line in text.splitlines():
            line = line.strip()
            if line:
                rows.append(json.loads(line))
        return rows


def load_halueval(path: str | Path, include_right_answers: bool = True) -> list[VeritasExample]:
    return HaluEvalLoader(path, include_right_answers=include_right_answers).load()
