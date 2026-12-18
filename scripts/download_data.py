"""Download public hallucination datasets into normalized JSONL.

Usage:
    python scripts/download_data.py --dataset halueval --out data/halueval.jsonl
    python scripts/download_data.py --dataset ragtruth --out data/ragtruth.jsonl

Requires the `datasets` package and internet access. HaluEval: QA split of
the public HaluEval benchmark (Li et al., EMNLP 2023). RAGTruth: public
RAG hallucination-span corpus (Niu et al., 2024).
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path


def download_halueval(out_path: Path, limit: int | None = None) -> None:
    from datasets import load_dataset

    ds = load_dataset("pminervini/HaluEval", "qa", split="data")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8") as fh:
        for i, row in enumerate(ds):
            if limit and i >= limit:
                break
            fh.write(json.dumps({
                "knowledge": row.get("knowledge", ""),
                "question": row.get("question", ""),
                "right_answer": row.get("right_answer", ""),
                "hallucinated_answer": row.get("hallucinated_answer", ""),
            }) + "\n")
    print(f"Wrote {min(limit or len(ds), len(ds))} rows to {out_path}")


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
            spans = []
            for span in row.get("spans", []) or []:
                spans.append({
                    "start": span.get("start", 0),
                    "end": span.get("end", 0),
                    "label": span.get("label", "hallucination"),
                })
            if not response:
                continue
            fh.write(json.dumps({
                "uid": f"ragtruth-{i}",
                "question": row.get("query", row.get("question", "")),
                "response": response,
                "passages": row.get("passages", row.get("context", "")) if isinstance(
                    row.get("passages", row.get("context")), list
                ) else [row.get("passages", row.get("context", ""))],
                "spans": spans,
            }) + "\n")
            written += 1
    print(f"Wrote {written} rows to {out_path}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", choices=["halueval", "ragtruth"], required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--limit", type=int, default=None, help="Max rows to write")
    args = parser.parse_args()

    if args.dataset == "halueval":
        download_halueval(args.out, args.limit)
    else:
        download_ragtruth(args.out, args.limit)


if __name__ == "__main__":
    main()
