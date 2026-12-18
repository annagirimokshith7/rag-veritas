"""Tests for the installable CLI and the report generator (no model downloads)."""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from veritas.cli import build_parser
from veritas.report import format_metric_row, render_markdown_report


def test_parser_accepts_all_subcommands():
    parser = build_parser()
    for argv in [
        ["doctor"],
        ["download-data", "--dataset", "halueval", "--out", "data/x.jsonl"],
        ["benchmark", "--data", "data/x.jsonl", "--dataset", "halueval"],
        ["ablation", "--data", "data/x.jsonl", "--dataset", "ragtruth"],
        ["demo", "--question", "q"],
        ["app", "--port", "9999"],
        ["run-all", "--dataset", "halueval", "--limit", "5"],
    ]:
        args = parser.parse_args(argv)
        assert args.command == argv[0]
        assert callable(args.func)


def test_parser_rejects_unknown_dataset():
    import pytest

    parser = build_parser()
    with pytest.raises(SystemExit):
        parser.parse_args(["benchmark", "--data", "d.jsonl", "--dataset", "nope"])


def test_format_metric_row():
    row = format_metric_row("x", {"accuracy": 0.9, "precision": 0.8, "recall": 0.7, "f1": 0.75})
    assert row.startswith("| x | 0.9000") and "0.7500" in row


def test_render_markdown_report_full():
    benchmark = {
        "dataset": "halueval",
        "n_examples": 10,
        "mean_veritas_score": 0.42,
        "mean_lexical_overlap": 0.61,
        "veritas_answer_level": {"accuracy": 0.9, "precision": 0.8, "recall": 0.7, "f1": 0.75},
        "veritas_claim_level": {"precision": 0.7, "recall": 0.6, "f1": 0.65, "tp": 7, "fp": 3, "fn": 4},
        "baseline_metrics": {"lexical_overlap": {"precision": 0.5, "recall": 0.5, "f1": 0.5, "threshold": 0.6}},
        "sample_reports": ["Question : q\nAnswer   : a"],
    }
    ablation = [
        {"variant": {"claims.strategy": "sentence"}, "metrics": {"precision": 0.6, "recall": 0.6, "f1": 0.6}},
    ]
    md = render_markdown_report(benchmark, ablation=ablation)
    assert "# RAG-Veritas Run Report" in md
    assert "Veritas answer-level detection metrics" in md
    assert "Baseline metrics" in md
    assert "claim-level metrics" in md
    assert "Ablation study" in md
    assert "claims.strategy=sentence" in md
    assert "Sample explainable reports" in md


def test_render_markdown_report_minimal():
    md = render_markdown_report({"dataset": "halueval", "n_examples": 1})
    assert "# RAG-Veritas Run Report" in md and "Examples evaluated: **1**" in md
