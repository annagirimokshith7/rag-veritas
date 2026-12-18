"""Component-isolating ablation study.

Answers the main paper's priority: "build modular, cross-domain evaluation
frameworks that isolate the contribution of individual mitigation components
and support ablation studies."

Each run flips exactly one axis while holding the others fixed:
    - claim strategy: atomic vs sentence
    - retriever: bm25 vs dense (only when generation is enabled)
    - support threshold: 0.4 / 0.5 / 0.6
    - top_k: 3 / 5 / 8 (only when generation is enabled)

Usage:
    python scripts/run_ablation.py --data data/ragtruth.jsonl --dataset ragtruth \
        --config configs/default.yaml --out results/ablation.json
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

from veritas.data.halueval import load_halueval, load_ragtruth  # noqa: E402  (type-only re-use)
from veritas.data.ragtruth import load_ragtruth as _load_ragtruth  # noqa: E402,F401
from veritas.metrics.veritas_metrics import evaluate_answer_level  # noqa: E402
from veritas.pipeline import PipelineConfig, VeritasPipeline  # noqa: E402
from scripts.run_benchmark import load_examples  # noqa: E402


def run_variant(config_dict: dict, overrides: dict, examples) -> dict:
    merged = dict(config_dict)
    for key, value in overrides.items():
        section, _, field = key.partition(".")
        if field:
            merged.setdefault(section, {})[field] = value
        else:
            merged[section] = value
    pipeline = VeritasPipeline(PipelineConfig.from_dict(merged))
    reports, _ = pipeline.run(examples)
    metrics = evaluate_answer_level(reports, examples)
    label = json.dumps(overrides, sort_keys=True)
    print(f"variant {label}: f1={metrics['f1']:.4f} recall={metrics['recall']:.4f}")
    return {"variant": overrides, "metrics": metrics}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--dataset", choices=["halueval", "ragtruth"], default="ragtruth")
    parser.add_argument("--config", type=Path, default=REPO_ROOT / "configs" / "default.yaml")
    parser.add_argument("--out", type=Path, default=Path("results/ablation.json"))
    parser.add_argument("--limit", type=int, default=None)
    args = parser.parse_args()

    import yaml

    config_dict = yaml.safe_load(args.config.read_text(encoding="utf-8")) or {}
    examples = load_examples(args.data, args.dataset)
    if args.limit:
        examples = examples[: args.limit]

    generate = bool((config_dict.get("generator") or {}).get("enabled", False))
    axes: list[dict] = [
        {"claims.strategy": "atomic"},
        {"claims.strategy": "sentence"},
        {"verifier.support_threshold": 0.4},
        {"verifier.support_threshold": 0.6},
    ]
    if generate:
        axes += [
            {"retriever.type": "dense"},
            {"retriever.top_k": 3},
            {"retriever.top_k": 8},
        ]

    results = [run_variant(config_dict, axis, examples) for axis in axes]
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"Ablation results written to {args.out}")


if __name__ == "__main__":
    main()
