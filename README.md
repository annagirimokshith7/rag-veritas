# RAG-Veritas

![CI](https://github.com/annagirimokshith7/rag-veritas/actions/workflows/ci.yml/badge.svg)
![Release](https://github.com/annagirimokshith7/rag-veritas/actions/workflows/release.yml/badge.svg)
![Python](https://img.shields.io/badge/python-3.10%20%7C%203.12-blue)
![License](https://img.shields.io/badge/license-MIT-green)

**A modular, claim-level hallucination detection and verification framework for Retrieval-Augmented Generation (RAG) systems.**

### ⬇️ One-click download & start

[![Download Windows](https://img.shields.io/badge/Download-Windows-0078D6?logo=windows&logoColor=white)](https://github.com/annagirimokshith7/rag-veritas/releases/latest/download/install.bat)
[![Download Linux / macOS](https://img.shields.io/badge/Download-Linux%20%2F%20macOS-FCC624?logo=linux&logoColor=black)](https://github.com/annagirimokshith7/rag-veritas/releases/latest/download/install.sh)

Download the file for your system and run it — it downloads the latest release,
installs everything into a private virtual environment, and starts the web app.
Re-running the same file later **updates** to the newest release.

> **The problem it solves:** LLM answers sound fluent even when the evidence
> does not support them. The main paper — C. Woesle et al., *"A Systematic
> Literature Review of Hallucinations in Large Language Models,"* **IEEE
> Access**, vol. 13, 2025 (IEEE Xplore doc. 11132297, open access) — states
> that existing metrics *fail to detect hallucinated content* and calls for
> modular verification frameworks. RAG-Veritas implements exactly that: every
> claim in an answer is checked against the evidence and receives an auditable
> verdict (✅ supported / ❓ unverifiable / ❌ refuted) with the evidence shown.
>
> **For evaluators:** see [`docs/SHOWCASE.md`](docs/SHOWCASE.md) (presentation
> guide, demo script, viva Q&A), the **Problem & Solution** tab in the web app,
> and [`docs/RESULTS.md`](docs/RESULTS.md) (real measured numbers).

Main paper: C. Woesle et al., *"A Systematic Literature Review of Hallucinations in Large Language Models,"* **IEEE Access**, vol. 13, published 21 August 2025 (IEEE Xplore doc. 11132297, open access).

## What it does

Given a question and evidence passages (with optional generation by a local LLM), RAG-Veritas:

1. **Retrieves** top-k passages (BM25 or dense).
2. **Generates** a grounded answer with a 4-bit-quantized open LLM (fits an RTX 4050/4060 laptop GPU).
3. **Decomposes** the answer into atomic claims.
4. **Verifies** every claim against the evidence with a DeBERTa-MNLI NLI model → `supported / refuted / unverifiable`.
5. **Scores** the whole answer (hallucination score 0–1) and **explains** every verdict with the exact evidence passage.

## Why this problem (main-paper mapping)

| RAG-Veritas component | Gap in the main IEEE paper it addresses |
|---|---|
| Claim-level NLI verification loop | Priority: *"develop integrated reasoning-and-verification loops that pre-empt hallucinations"* |
| Config-isolated ablation harness (`scripts/run_ablation.py`) | Priority: *"build modular, cross-domain evaluation frameworks that isolate the contribution of individual mitigation components"* |
| Benchmark vs fluency/overlap metrics (`scripts/run_benchmark.py`) | Finding: *"existing evaluation metrics often fail to detect hallucinated content"* |
| Per-claim verdicts with evidence spans | Finding: black-box behavior / lack of interpretability in detection pipelines |

> 🌐 **Guide website:** the full installation & usage guide, results, and showcase are published as a website in the repository Pages (see `.github/workflows/docs.yml` — enable under *Settings → Pages → Source: GitHub Actions*).

## Quickstart (product install)

```bash
git clone https://github.com/annagirimokshith7/rag-veritas && cd rag-veritas
pip install -e .                # add ".[dense]" for dense retrieval, ".[dev]" for tests

veritas doctor                  # environment check with visible output
veritas run-all --dataset halueval --limit 200
```

**`veritas run-all` is the one-command product run**: it downloads the dataset,
runs the benchmark and the component-isolating ablation study, and writes
visible outputs to `results/`:

| Output | Content |
|---|---|
| `results/benchmark.json` | raw metrics + config |
| `results/benchmark.md` | metric tables (Veritas vs baselines) |
| `results/ablation.json` | per-variant metrics, one axis changed at a time |
| `results/report.md` | **the full human-readable report** with per-claim explainable sample reports |

All commands:

```bash
veritas doctor                                            # environment check
veritas download-data --dataset halueval --out data/halueval.jsonl --limit 500
veritas benchmark --data data/halueval.jsonl --dataset halueval --limit 200
veritas ablation   --data data/halueval.jsonl --dataset halueval --limit 200
veritas demo --question "Who wrote Pride and Prejudice?" \
             --evidence "Pride and Prejudice is an 1813 novel by Jane Austen."
veritas app                                               # Streamlit web UI
```

Hardware note: the 4-bit quantized 3B generator + DeBERTa verifier fit a laptop
GPU (RTX 4050/4060, 4–6 GB VRAM). Enable generation with
`generator.enabled: true` in `configs/default.yaml` (the web app enables it
automatically). Verification-only benchmarking (pre-generated answers, e.g.
HaluEval) runs fine on CPU.

## Project layout

```
src/veritas/
  cli.py       `veritas` command: doctor / download-data / benchmark /
               ablation / demo / app / run-all
  app.py       Streamlit web app (veritas app)
  report.py    Markdown report generator
  data/        HaluEval + RAGTruth loaders -> VeritasExample
  data_download.py  dataset fetchers
  rag/         retrievers (BM25/dense) + generator (HF, 4-bit)
  verify/      claim decomposition, NLI verifier, verdict scoring
  metrics/     baseline metrics + Veritas answer/claim-level metrics
  explain/     human-readable reports and inline highlighting
  pipeline.py  orchestration + ablation switches
  ablation.py  component-isolating ablation engine
scripts/       deprecated thin wrappers around the veritas CLI
tests/         14 unit tests of the pure-Python core (no model downloads)
docs/          REPORT.md (academic write-up), REFERENCES.md
AGENTS.md      multi-agent coordination protocol (read before contributing)
HANDOFF.md     project state + one-line continuation for any AI
```

## Tests

```bash
python -m pytest tests/ -v     # 14 passed
```

## Datasets

- **HaluEval** (Li et al., EMNLP 2023) — QA split with right/hallucinated answer pairs.
- **RAGTruth** (Niu et al., 2024) — RAG responses with hallucinated-span annotations (enables claim-level evaluation).

## License

MIT (code). Datasets follow their own licenses.
