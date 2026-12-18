"""Component-isolating ablation study.

Answers the main paper's priority: "build modular, cross-domain evaluation
frameworks that isolate the contribution of individual mitigation components
and support ablation studies." Each variant flips exactly one axis while
holding the others fixed.
"""

from __future__ import annotations

from .metrics.veritas_metrics import evaluate_answer_level
from .pipeline import PipelineConfig, VeritasPipeline


def _merged_config(config_dict: dict, overrides: dict) -> dict:
    merged = dict(config_dict)
    for key, value in overrides.items():
        section, _, field = key.partition(".")
        if field:
            merged.setdefault(section, {})[field] = value
        else:
            merged[section] = value
    return merged


def run_ablation_study(config_dict: dict, examples, axes: list[dict] | None) -> list[dict]:
    generate = bool((config_dict.get("generator") or {}).get("enabled", False))
    if axes is None:
        axes = [
            {"claims.strategy": "atomic"},
            {"claims.strategy": "sentence"},
            {"verifier.support_threshold": 0.4},
            {"verifier.support_threshold": 0.6},
            {"verifier.answer_flag_threshold": 0.6},
            {"verifier.answer_flag_threshold": 0.7},
        ]
        if generate:
            axes += [
                {"retriever.type": "dense"},
                {"retriever.top_k": 3},
                {"retriever.top_k": 8},
            ]

    results: list[dict] = []
    for overrides in axes:
        pipeline = VeritasPipeline(PipelineConfig.from_dict(_merged_config(config_dict, overrides)))
        reports, _ = pipeline.run(examples)
        metrics = evaluate_answer_level(reports, examples)
        label = ", ".join(f"{k}={v}" for k, v in overrides.items()) or "(default)"
        print(f"variant {label}: f1={metrics['f1']:.4f} recall={metrics['recall']:.4f}")
        results.append({"variant": overrides, "metrics": metrics})
    return results
