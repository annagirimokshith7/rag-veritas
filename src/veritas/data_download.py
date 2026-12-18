"""Dataset download helpers (HaluEval, RAGTruth) shared by CLI and scripts."""

from __future__ import annotations

import json
from pathlib import Path


def download_halueval(out_path: Path, limit: int | None = None) -> None:
    from datasets import load_dataset

    ds = load_dataset("pminervini/HaluEval", "qa", split="data")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    written = 0
    with out_path.open("w", encoding="utf-8") as fh:
        for i, row in enumerate(ds):
            if limit and written >= limit:
                break
            fh.write(json.dumps({
                "knowledge": row.get("knowledge", ""),
                "question": row.get("question", ""),
                "right_answer": row.get("right_answer", ""),
                "hallucinated_answer": row.get("hallucinated_answer", ""),
            }) + "\n")
            written += 1
    print(f"Wrote {written} rows to {out_path}")


def download_ragtruth(out_path: Path, limit: int | None = None) -> None:
    """Normalize the wandb/RAGTruth-processed schema to Veritas JSONL.

    Real schema (verified against the Hub): id, query, context, output,
    hallucination_labels (JSON string of spans with start/end/label_type).
    Span types 'Evident Conflict' and 'Baseless Info' are both hallucinations.
    """
    from datasets import load_dataset

    ds = load_dataset("wandb/RAGTruth-processed", split="train")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    written = 0
    with out_path.open("w", encoding="utf-8") as fh:
        for row in ds:
            if limit and written >= limit:
                break
            response = (row.get("output") or "").strip()
            if not response:
                continue
            context = (row.get("context") or "").strip()
            try:
                raw_spans = json.loads(row.get("hallucination_labels") or "[]")
            except (json.JSONDecodeError, TypeError):
                raw_spans = []
            spans = []
            for span in raw_spans:
                start, end = int(span.get("start", 0)), int(span.get("end", 0))
                if end > start and span.get("label_type"):
                    spans.append({"start": start, "end": end, "label": "hallucination"})
            fh.write(json.dumps({
                "uid": f"ragtruth-{row.get('id', written)}",
                "question": row.get("query", ""),
                "response": response,
                "passages": [context] if context else [],
                "spans": spans,
            }) + "\n")
            written += 1
    print(f"Wrote {written} rows to {out_path}")
