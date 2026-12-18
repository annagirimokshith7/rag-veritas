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
    from datasets import load_dataset

    ds = load_dataset("wandb/RAGTruth-processed", split="train")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    written = 0
    with out_path.open("w", encoding="utf-8") as fh:
        for i, row in enumerate(ds):
            if limit and written >= limit:
                break
            response = row.get("response") or row.get("answer") or ""
            if not response:
                continue
            passages = row.get("passages", row.get("context", ""))
            if not isinstance(passages, list):
                passages = [passages] if passages else []
            spans = [
                {
                    "start": span.get("start", 0),
                    "end": span.get("end", 0),
                    "label": span.get("label", "hallucination"),
                }
                for span in (row.get("spans") or [])
            ]
            fh.write(json.dumps({
                "uid": f"ragtruth-{i}",
                "question": row.get("query", row.get("question", "")),
                "response": response,
                "passages": passages,
                "spans": spans,
            }) + "\n")
            written += 1
    print(f"Wrote {written} rows to {out_path}")
