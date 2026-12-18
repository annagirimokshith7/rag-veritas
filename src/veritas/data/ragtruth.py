"""RAGTruth dataset loader.

RAGTruth annotates hallucinated spans inside RAG responses, with the retrieved
passages available per query. Each row becomes a VeritasExample with
evidences = retrieved passages and span_labels = annotated hallucinated spans
(used for claim-level evaluation of Veritas verdicts).

Download locally with:
    python scripts/download_data.py --dataset ragtruth --out data/ragtruth.jsonl
"""

from __future__ import annotations

import json
from pathlib import Path

from .halueval import VeritasExample


class RAGTruthLoader:
    """Load a normalized RAGTruth JSONL file into VeritasExamples.

    Expected row shape (as produced by scripts/download_data.py):
        {
          "uid": str,
          "question": str,
          "response": str,
          "passages": [str, ...],
          "spans": [{"start": int, "end": int, "label": "hallucination" | ...}, ...]
        }
    """

    def __init__(self, path: str | Path):
        self.path = Path(path)

    def load(self) -> list[VeritasExample]:
        examples: list[VeritasExample] = []
        for line in self.path.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if not line:
                continue
            row = json.loads(line)
            passages = row.get("passages") or []
            spans = row.get("spans") or []
            response = row.get("response") or ""
            span_labels: list[tuple[str, bool]] = []
            any_hallucinated = False
            for span in spans:
                start, end = int(span.get("start", 0)), int(span.get("end", 0))
                text = response[start:end].strip()
                is_hallucinated = span.get("label") == "hallucination"
                any_hallucinated = any_hallucinated or is_hallucinated
                if text:
                    span_labels.append((text, is_hallucinated))
            examples.append(
                VeritasExample(
                    uid=row.get("uid") or f"ragtruth-{len(examples)}",
                    question=row.get("question") or "",
                    answer=response,
                    evidences=[p for p in passages if p],
                    hallucination_label=1.0 if any_hallucinated else 0.0,
                    span_labels=span_labels,
                    source="ragtruth",
                )
            )
        return examples


def load_ragtruth(path: str | Path) -> list[VeritasExample]:
    return RAGTruthLoader(path).load()
