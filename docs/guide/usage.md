# Run the product — step-by-step usage guide

Every command below is part of the installed `veritas` command. Run
`veritas --help` anytime to see them all.

---

## Step 1 — Check your environment

```bash
veritas doctor
```

Prints installed libraries, CUDA availability, and the configured models.
If this runs, the product is installed correctly.

## Step 2 — One-command end-to-end run (recommended first run)

```bash
veritas run-all --dataset halueval --limit 200
```

This single command:

1. runs the environment check,
2. downloads the HaluEval dataset (200 question/answer pairs → 400 examples),
3. runs the full Veritas benchmark (claim decomposition → NLI verification →
   verdicts → scores → baselines),
4. runs the component-isolating ablation study,
5. writes visible outputs to `results/`:

| File | What it contains |
|---|---|
| `results/benchmark.json` | raw metrics + full config |
| `results/benchmark.md` | metric tables (Veritas vs baselines) |
| `results/ablation.json` | per-variant metrics, one axis changed at a time |
| **`results/report.md`** | **the human-readable report with per-claim explainable sample reports — open this one** |

Run on the second dataset (annotated spans, claim-level metrics):

```bash
veritas run-all --dataset ragtruth --limit 300
```

## Step 3 — Individual commands (what each does)

### Download a dataset

```bash
veritas download-data --dataset halueval --out data/halueval.jsonl --limit 200
veritas download-data --dataset ragtruth --out data/ragtruth.jsonl --limit 300
```

### Run only the benchmark

```bash
veritas benchmark --data data/halueval.jsonl --dataset halueval \
    --config configs/cpu-benchmark.yaml --limit 200
```

### Run only the ablation study

```bash
veritas ablation --data data/halueval.jsonl --dataset halueval --limit 200
```

### Audit one question in the terminal (generation mode, needs GPU or small model)

```bash
veritas demo --question "Who wrote Pride and Prejudice?" \
             --evidence "Pride and Prejudice is an 1813 novel by Jane Austen."
```

Output: the answer with per-claim verdicts
(`SUPPORTED` / `UNVERIFIABLE` / `REFUTED`), NLI scores, the evidence passage
for each claim, a hallucination score, and a highlighted answer.

## Step 4 — The web app (best way to *show* the product)

```bash
veritas app
```

Opens `http://localhost:8501` in your browser with two tabs:

- **Audit tab** — type a question + evidence passages, click *Audit answer*:
  you get the hallucination score, the answer with inline
  ✅/❓/❌ markers, and every claim's verdict with its evidence.
- **Problem & Solution tab** — a presentation-ready page explaining exactly
  which problem (from the main IEEE paper) each component solves. Use this
  with evaluators.

> Demo tip: run the Audit tab twice — once with correct evidence, once with
> evidence that does not contain the answer. The verdicts flip from ✅ to
> ❌/❓ and the answer gets flagged. That is the wow moment.

## Step 5 — Presenting the results

- Open `results/report.md` (written by `veritas run-all`).
- Follow [How to showcase it](../SHOWCASE.md) for the full presentation script,
  architecture diagram, evidence binder, and viva Q&A.
- All measured numbers published by this project are in
  [Results](../RESULTS.md), with exact reproduction commands.

## Troubleshooting

| Symptom | Fix |
|---|---|
| `'veritas' is not recognized` (Windows) | the command lives inside the installer's private venv. Use the launcher: `& "$env:USERPROFILE\rag-veritas\rag-veritas.bat" app`, or activate first: `& "$env:USERPROFILE\rag-veritas\.venv\Scripts\Activate.ps1"` then `veritas app`. From-source installs can always use `python -m veritas app` |
| `veritas: command not found` (Linux/macOS) | use the full path `~/rag-veritas/.venv/bin/veritas app`, or activate first: `source ~/rag-veritas/.venv/bin/activate` |
| `torch`/`transformers` MISSING in `veritas doctor` | `pip install -e .` inside the activated venv |
| First model download is slow | models are cached after the first run (`~/.cache/huggingface`) |
| Generation mode out of memory | keep `load_in_4bit: true`, prefer 3B models, close other GPU apps |
| Dataset download rate-limited | re-run; or set a (free) `HF_TOKEN` environment variable |
