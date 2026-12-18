"""Run the Veritas benchmark on a dataset and compare against baseline metrics.

Usage:
    python scripts/run_benchmark.py --data data/halueval.jsonl --dataset halueval \
        --config configs/default.yaml --out results/benchmark.json

Outputs answer-level Veritas metrics, baseline metric tables, and per-example
explainable reports (first N examples) to the output JSON.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

from veritas.data.halueval import load_halueval  # noqa: E402
from veritas.data.ragtruth import load_ragtruth  # noqa: E402
from veritas.metrics.baselines import lexical_overlap  # noqa: E402
from veritas.metrics.veritas_metrics import evaluate_answer_level, evaluate_claim_level  # noqa: E402
from veritas.pipeline import VeritasPipeline, PipelineConfig  # noqa: E402
from veritas.explain.render import render_report  # noqa: E402


def load_examples(path: Path, kind: str):
    if kind == "halueval":
        return load_halueval(path)
    if kind == "ragtruth":
        return load_ragtruth(path)
    raise ValueError(f"Unknown dataset kind: {kind}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--dataset", choices=["halueval", "ragtruth"], default="halueval")
    parser.add_argument("--config", type=Path, default=REPO_ROOT / "configs" / "default.yaml")
    parser.add_argument("--out", type=Path, default=Path("results/benchmark.json"))
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--report-examples", type=int, default=5)
    args = parser.parse_args()

    config_dict = {}
    if args.config.exists():
        import yaml

        config_dict = yaml.safe_load(args.config.read_text(encoding="utf-8")) or {}

    examples = load_examples(args.data, args.dataset)
    if args.limit:
        examples = examples[: args.limit]
    if not examples:
        raise SystemExit("No examples loaded - check the data file.")

    pipeline = VeritasPipeline(PipelineConfig.from_dict(config_dict))
    reports, baseline_rows = pipeline.run(examples)

    answer_metrics = evaluate_answer_level(reports, examples)
    claim_metrics = evaluate_claim_level(reports, examples) if examples[0].span_labels else None

    baseline_table: dict[str, dict[str, float]] = {}
    for name in pipeline.config.baseline_metrics:
        if name not in baseline_rows[0]:
            continue
        values = [row.get(name, 0.0) for row in baseline_rows]
        labels = [int(ex.hallucination_label == 1.0) for ex in examples]
        # Baselines score "groundedness": treat low score as hallucination flag.
        threshold = sum(values) / len(values) if values else 0.0
        preds = [int(v < threshold) for v in values]
        tp = sum(1 for p, y in zip(preds, labels) if p == 1 and y == 1)
        fp = sum(1 for p, y in zip(preds, labels) if p == 1 and y == 0)
        fn = sum(1 for p, y in zip(preds, labels) if p == 0 and y == 1)
        precision = tp / (tp + fp) if tp + fp else 0.0
        recall = tp / (tp + fn) if tp + fn else 0.0
        f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
        baseline_table[name] = {"precision": precision, "recall": recall, "f1": f1, "threshold": threshold}

    sample_reports = [render_report(r) for r in reports[: args.report_examples]]

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(
        json.dumps(
            {
                "dataset": args.dataset,
                "n_examples": len(examples),
                "config": pipeline.config.__dict__,
                "veritas_answer_level": answer_metrics,
                "veritas_claim_level": claim_metrics,
                "baseline_metrics": baseline_table,
                "mean_veritas_score": (sum(r.hallucination_score for r in reports) / len(reports)) if reports else 0.0,
                "mean_lexical_overlap": (
                    sum(lexical_overlap(ex.answer, ex.evidences) for ex in examples) / len(examples)
                ),
                "sample_reports": sample_reports,
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    print(json.dumps({"veritas_answer_level": answer_metrics, "veritas_claim_level": claim_metrics}, indent=2))
    print(f"Full results written to {args.out}")


if __name__ == "__main__":
    main()
