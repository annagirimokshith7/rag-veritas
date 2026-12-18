"""The `veritas` command-line interface.

Subcommands:
    doctor         environment check (works even without torch installed)
    download-data  fetch HaluEval / RAGTruth into normalized JSONL
    benchmark      run the Veritas benchmark and write JSON + Markdown outputs
    ablation       run the component-isolating ablation study
    demo           audit one question/evidence pair in the terminal
    app            launch the Streamlit web app
    run-all        doctor -> download-data -> benchmark -> ablation -> report
"""

from __future__ import annotations

import argparse
import json
import subprocess
import os
import sys
from pathlib import Path

from .metrics.baselines import lexical_overlap
from .metrics.veritas_metrics import evaluate_answer_level, evaluate_claim_level
from .pipeline import PipelineConfig, VeritasPipeline
from .report import render_markdown_report

DEFAULT_CONFIG = Path("configs/default.yaml")


def _load_config(path: Path | str) -> dict:
    path = Path(path)
    if path.exists():
        import yaml

        return yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    return {}


def load_examples(path: Path, kind: str):
    from .data.halueval import load_halueval
    from .data.ragtruth import load_ragtruth

    if kind == "halueval":
        return load_halueval(path)
    if kind == "ragtruth":
        return load_ragtruth(path)
    raise ValueError(f"Unknown dataset kind: {kind!r}")


def cmd_doctor(args: argparse.Namespace) -> int:
    """Print an environment report. Never raises on missing optional deps."""
    print("RAG-Veritas environment check")
    print("=" * 60)
    print(f"python          : {sys.version.split()[0]}")

    def check(name: str, import_fn, describe):
        try:
            value = describe(import_fn())
            print(f"{name:<16}: {value}")
            return True
        except Exception as exc:  # noqa: BLE001 - doctor must not crash
            print(f"{name:<16}: MISSING ({exc.__class__.__name__})")
            return False

    check("torch", lambda: __import__("torch"), lambda t: t.__version__)
    check("cuda", lambda: __import__("torch"), lambda t: "available" if t.cuda.is_available() else "not available")
    check("transformers", lambda: __import__("transformers"), lambda t: t.__version__)
    check("datasets", lambda: __import__("datasets"), lambda t: t.__version__)
    check("rank_bm25", lambda: __import__("rank_bm25"), lambda t: "ok")
    check("rouge_score", lambda: __import__("rouge_score"), lambda t: "ok")
    check("streamlit", lambda: __import__("streamlit"), lambda t: t.__version__)
    check("yaml", lambda: __import__("yaml"), lambda t: "ok")
    check("pypdf", lambda: __import__("pypdf"), lambda m: m.__version__)

    config = _load_config(Path(args.config))
    gen_cfg = config.get("generator") or {}
    gen = gen_cfg.get("model_name", "Qwen/Qwen2.5-3B-Instruct")
    backend = gen_cfg.get("backend", "local")
    nli = (config.get("verifier") or {}).get("nli_model", "MoritzLaurer/DeBERTa-v3-base-mnli-fever-anli")
    device = "remote-api" if backend == "openai" else None
    if device is None:
        try:
            import torch

            if torch.cuda.is_available():
                device = f"cuda ({torch.cuda.get_device_name(0)})"
            elif getattr(torch, "mps", None) and torch.backends.mps.is_available():
                device = "mps"
            else:
                device = "cpu (no GPU detected)"
        except Exception:
            device = "unknown (torch missing)"
    print("-" * 60)
    print(f"generator model : {gen}")
    print(f"generator mode  : {backend}" + (f" ({gen_cfg.get('api_base')})" if backend == "openai" else ""))
    print(f"compute device  : {device}")
    print(f"verifier model  : {nli}")
    print("-" * 60)
    print("Next: veritas run-all --dataset halueval --limit 200")
    return 0


def cmd_download_data(args: argparse.Namespace) -> int:
    from .data_download import download_halueval, download_ragtruth

    if args.dataset == "halueval":
        download_halueval(args.out, args.limit)
    else:
        download_ragtruth(args.out, args.limit)
    return 0


def run_benchmark(args: argparse.Namespace) -> dict:
    """Shared benchmark logic used by `veritas benchmark` and `run-all`."""
    config_dict = _load_config(args.config)
    examples = load_examples(args.data, args.dataset)
    if args.limit:
        examples = examples[: args.limit]
    if not examples:
        raise SystemExit("No examples loaded - check the data file.")

    pipeline = VeritasPipeline(PipelineConfig.from_dict(config_dict))
    reports, baseline_rows = pipeline.run(examples)

    answer_metrics = evaluate_answer_level(reports, examples)
    has_span_labels = any(ex.span_labels for ex in examples)
    claim_metrics = evaluate_claim_level(reports, examples) if has_span_labels else None

    baseline_table: dict[str, dict[str, float]] = {}
    for name in pipeline.config.baseline_metrics:
        if name not in baseline_rows[0]:
            continue
        values = [row.get(name, 0.0) for row in baseline_rows]
        labels = [int(ex.hallucination_label == 1.0) for ex in examples]
        threshold = sum(values) / len(values) if values else 0.0
        preds = [int(v < threshold) for v in values]
        tp = sum(1 for p, y in zip(preds, labels) if p == 1 and y == 1)
        fp = sum(1 for p, y in zip(preds, labels) if p == 1 and y == 0)
        fn = sum(1 for p, y in zip(preds, labels) if p == 0 and y == 1)
        precision = tp / (tp + fp) if tp + fp else 0.0
        recall = tp / (tp + fn) if tp + fn else 0.0
        f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
        baseline_table[name] = {"precision": precision, "recall": recall, "f1": f1, "threshold": threshold}

    return {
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
        "sample_reports": [_render(r) for r in reports[: args.report_examples]],
    }


def _render(report):
    from .explain.render import render_report

    return render_report(report)


def cmd_benchmark(args: argparse.Namespace) -> int:
    benchmark = run_benchmark(args)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(benchmark, indent=2), encoding="utf-8")
    md_path = args.out.with_suffix(".md")
    md_path.write_text(render_markdown_report(benchmark), encoding="utf-8")

    answer = benchmark["veritas_answer_level"]
    print(json.dumps(answer, indent=2))
    print(f"\nJSON output : {args.out}")
    print(f"MD report   : {md_path}")
    return 0


def cmd_ablation(args: argparse.Namespace) -> int:
    from .ablation import run_ablation_study

    config_dict = _load_config(args.config)
    examples = load_examples(args.data, args.dataset)
    if args.limit:
        examples = examples[: args.limit]
    results = run_ablation_study(config_dict, examples, axes=None)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(results, indent=2), encoding="utf-8")

    print("\nAblation summary (answer-level F1 per variant):")
    for variant in results:
        overrides = ", ".join(f"{k}={v}" for k, v in variant["variant"].items()) or "(default)"
        print(f"  {overrides:<60} F1={variant['metrics']['f1']:.4f}")
    print(f"\nJSON output : {args.out}")
    return 0


def cmd_demo(args: argparse.Namespace) -> int:
    from .data.halueval import VeritasExample
    from .explain.render import highlight_answer, render_report

    config_dict = _load_config(Path(args.config))
    config_dict.setdefault("generator", {})["enabled"] = True
    pipeline = VeritasPipeline(PipelineConfig.from_dict(config_dict))
    example = VeritasExample(
        uid="demo",
        question=args.question,
        answer="",
        evidences=[e for e in args.evidence if e],
    )
    report, _ = pipeline.process_example(example)
    print(render_report(report))
    print("\nHighlighted answer:\n" + highlight_answer(report))
    return 0


def cmd_app(args: argparse.Namespace) -> int:
    app_path = Path(__file__).resolve().parent / "app.py"
    cmd = [sys.executable, "-m", "streamlit", "run", str(app_path), "--server.port", str(args.port)]
    if args.headless:
        cmd.append("--server.headless")
        cmd.append("true")
    print(f"Launching web app on http://localhost:{args.port} ...")
    env = dict(os.environ, VERITAS_PORT=str(args.port))
    try:
        return subprocess.call(cmd, env=env)
    except FileNotFoundError:
        print("streamlit is not installed. Install with: pip install 'rag-veritas[app]'", file=sys.stderr)
        return 1


def cmd_run_all(args: argparse.Namespace) -> int:
    """The one-command product run: everything end-to-end with visible output."""
    print(">>> [1/4] environment check")
    cmd_doctor(args)
    print("\n>>> [2/4] downloading data")
    data_path = Path(args.data)
    if not data_path.exists():
        ns = argparse.Namespace(dataset=args.dataset, out=data_path, limit=args.download_limit)
        cmd_download_data(ns)
    else:
        print(f"Using existing data file: {data_path}")

    print("\n>>> [3/4] running benchmark")
    ns = argparse.Namespace(
        data=data_path,
        dataset=args.dataset,
        config=Path(args.config),
        limit=args.limit,
        out=Path(args.out) / "benchmark.json",
        report_examples=args.report_examples,
    )
    benchmark = run_benchmark(ns)
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "benchmark.json").write_text(json.dumps(benchmark, indent=2), encoding="utf-8")
    (out_dir / "benchmark.md").write_text(render_markdown_report(benchmark), encoding="utf-8")
    answer = benchmark["veritas_answer_level"]
    print(json.dumps(answer, indent=2))

    print("\n>>> [4/4] running ablation study")
    from .ablation import run_ablation_study

    examples = load_examples(data_path, args.dataset)
    if args.limit:
        examples = examples[: args.limit]
    config_dict = _load_config(Path(args.config))
    results = run_ablation_study(config_dict, examples, axes=None)
    (out_dir / "ablation.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
    (out_dir / "report.md").write_text(
        render_markdown_report(benchmark, ablation=results), encoding="utf-8"
    )
    print("\n" + "=" * 60)
    print("ALL OUTPUTS WRITTEN:")
    for name in ("benchmark.json", "benchmark.md", "ablation.json", "report.md"):
        p = out_dir / name
        print(f"  {p}  ({p.stat().st_size} bytes)")
    print(f"\nFull human-readable report: {out_dir / 'report.md'}")
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="veritas",
        description="RAG-Veritas: claim-level hallucination detection for RAG systems.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p = sub.add_parser("doctor", help="environment check; prints what is installed")
    p.add_argument("--config", default=str(DEFAULT_CONFIG))
    p.set_defaults(func=cmd_doctor)

    p = sub.add_parser("download-data", help="download HaluEval or RAGTruth to JSONL")
    p.add_argument("--dataset", choices=["halueval", "ragtruth"], required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--limit", type=int, default=None)
    p.set_defaults(func=cmd_download_data)

    p = sub.add_parser("benchmark", help="run the Veritas benchmark")
    p.add_argument("--data", type=Path, required=True)
    p.add_argument("--dataset", choices=["halueval", "ragtruth"], default="halueval")
    p.add_argument("--config", default=str(DEFAULT_CONFIG))
    p.add_argument("--out", type=Path, default=Path("results/benchmark.json"))
    p.add_argument("--limit", type=int, default=None)
    p.add_argument("--report-examples", type=int, default=5)
    p.set_defaults(func=cmd_benchmark)

    p = sub.add_parser("ablation", help="run the component-isolating ablation study")
    p.add_argument("--data", type=Path, required=True)
    p.add_argument("--dataset", choices=["halueval", "ragtruth"], default="ragtruth")
    p.add_argument("--config", default=str(DEFAULT_CONFIG))
    p.add_argument("--out", type=Path, default=Path("results/ablation.json"))
    p.add_argument("--limit", type=int, default=None)
    p.set_defaults(func=cmd_ablation)

    p = sub.add_parser("demo", help="audit one question/evidence pair in the terminal")
    p.add_argument("--question", required=True)
    p.add_argument("--evidence", nargs="*", default=[])
    p.add_argument("--config", default=str(DEFAULT_CONFIG))
    p.set_defaults(func=cmd_demo)

    p = sub.add_parser("app", help="launch the Streamlit web app")
    p.add_argument("--port", type=int, default=8501)
    p.add_argument("--headless", action="store_true")
    p.set_defaults(func=cmd_app)

    p = sub.add_parser("run-all", help="end-to-end product run with visible outputs")
    p.add_argument("--dataset", choices=["halueval", "ragtruth"], default="halueval")
    p.add_argument("--data", type=Path, default=Path("data/halueval.jsonl"))
    p.add_argument("--config", default=str(DEFAULT_CONFIG))
    p.add_argument("--limit", type=int, default=200)
    p.add_argument("--download-limit", type=int, default=None)
    p.add_argument("--out", type=Path, default=Path("results"))
    p.add_argument("--report-examples", type=int, default=5)
    p.set_defaults(func=cmd_run_all)
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return args.func(args)
