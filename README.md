# RAG-Veritas

**A modular, claim-level hallucination detection and verification framework for Retrieval-Augmented Generation (RAG) systems.**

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

## Quickstart

```bash
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt

# 1. Download a public benchmark (requires internet)
python scripts/download_data.py --dataset halueval --out data/halueval.jsonl --limit 500

# 2. Run the benchmark (verification on pre-generated answers, CPU or GPU)
python scripts/run_benchmark.py --data data/halueval.jsonl --dataset halueval --limit 200

# 3. Run the component-isolating ablation study
python scripts/run_ablation.py --data data/halueval.jsonl --dataset halueval --limit 200

# 4. Interactive demo (CLI)
python scripts/demo_app.py --question "Who wrote Pride and Prejudice?" \
    --evidence "Pride and Prejudice is an 1813 novel by Jane Austen."

# 5. Web UI demo
streamlit run scripts/demo_app.py -- --ui
```

### Enabling generation (uses your GPU)

Set in `configs/default.yaml`:

```yaml
generator:
  enabled: true
  model_name: meta-llama/Llama-3.2-3B-Instruct   # or any HF model
  load_in_4bit: true
```

On an RTX 4050/4060 (4-6 GB VRAM) keep `load_in_4bit: true` and prefer 3B models.

## Project layout

```
src/veritas/
  data/        HaluEval + RAGTruth loaders -> VeritasExample
  rag/         retrievers (BM25/dense) + generator (HF, 4-bit)
  verify/      claim decomposition, NLI verifier, verdict scoring
  metrics/     baseline metrics + Veritas answer/claim-level metrics
  explain/     human-readable reports and inline highlighting
  pipeline.py  orchestration + ablation switches
scripts/       download_data, run_benchmark, run_ablation, demo_app
tests/         9 unit tests of the pure-Python core (no model downloads)
docs/          REPORT.md (academic write-up), REFERENCES.md
```

## Tests

```bash
python -m pytest tests/ -q     # 9 passed
```

## Datasets

- **HaluEval** (Li et al., EMNLP 2023) — QA split with right/hallucinated answer pairs.
- **RAGTruth** (Niu et al., 2024) — RAG responses with hallucinated-span annotations (enables claim-level evaluation).

## License

MIT (code). Datasets follow their own licenses.
