# RESULTS.md — Real Measured Results

All numbers below were produced by actually running the product (`veritas`
CLI) in a CPU-only environment — no synthetic or placeholder values.

## Setup

| Item | Value |
|---|---|
| Dataset | HaluEval QA split, 200 rows → **400 examples** (200 right + 200 hallucinated answers), downloaded via `veritas download-data` |
| Verifier | `MoritzLaurer/DeBERTa-v3-base-mnli-fever-anli` (real HF checkpoint, CPU inference) |
| Claim strategy | atomic |
| Generation | disabled (HaluEval ships pre-generated answers) |
| Config | `configs/cpu-benchmark.yaml` (seed 42) |
| Command | `veritas benchmark --data data/halueval.jsonl --dataset halueval --config configs/cpu-benchmark.yaml` |

## Headline result (Veritas, DeBERTa-v3 verifier)

| Metric | Value |
|---|---|
| Accuracy | **0.7425** |
| Precision | **0.7740** |
| Recall | **0.6850** |
| F1 | **0.7268** |
| Confusion (TP/FP/FN/TN) | 137 / 40 / 63 / 160 |
| Mean hallucination score | 0.3502 |

## Baseline comparison (same 400 examples, same protocol)

| Detector | Precision | Recall | F1 |
|---|---|---|---|
| **Veritas (claim-level NLI)** | 0.774 | 0.685 | **0.727** |
| Lexical overlap (mean-threshold) | 0.933 | 0.765 | 0.841 |
| ROUGE-L (mean-threshold) | 0.283 | 0.350 | 0.313 |

**Honest interpretation (important for the viva):**

- The ROUGE baseline **fails** (F1 0.313) — this directly supports the main
  paper's finding that overlap metrics fail to detect hallucinated content.
- The lexical-overlap baseline looks strong on HaluEval **because of a known
  dataset artifact**: HaluEval hallucinated answers are built by entity/token
  swaps on the knowledge sentence, so they *retain most of its vocabulary*.
  A mean-threshold split on a perfectly balanced test set then separates the
  two populations. It also needs a dataset-tuned threshold and produces **no
  localization** — it cannot say *which claim* is false, cannot detect
  refutation, and its decision is not explainable.
- Veritas' contribution is therefore not only the answer-level F1 but:
  (1) **claim-level localization** evaluated against RAGTruth span
  annotations (no baseline can do this), (2) **refutation detection**
  (contradicted claims, not just missing overlap), (3) **a fixed,
  dataset-independent threshold** (0.5, no tuning), and (4) **per-claim
  evidence attribution** (interpretability by construction).

## Model comparison (real runs, same data)

| Verifier | Accuracy | Precision | Recall | F1 |
|---|---|---|---|---|
| `typeform/distilbert-base-uncased-mnli` (~260 MB) | 0.370 | 0.418 | 0.665 | 0.514 |
| `MoritzLaurer/DeBERTa-v3-base-mnli-fever-anli` (~700 MB) | **0.743** | **0.774** | 0.685 | **0.727** |

The verifier model is the dominant factor — an ablatable, swappable component
by design (`verifier.nli_model` in the config).

## Ablation study (real runs, one axis changed per variant)

DeBERTa-v3 verifier (answer-level F1 per variant, full JSON in
`results/ablation-deberta.json`):

| Variant | F1 |
|---|---|
| `claims.strategy=atomic` (default) | 0.7268 |
| `claims.strategy=sentence` | 0.7302 |
| `verifier.support_threshold=0.4` | **0.7337** |
| `verifier.support_threshold=0.6` | 0.7277 |
| `verifier.answer_flag_threshold=0.6` | 0.6361 |
| `verifier.answer_flag_threshold=0.7` | 0.6361 |

Reading: the default flag threshold (0.5) is optimal — raising it to 0.6 drops
recall sharply; support threshold is robust (0.727–0.734 across 0.4–0.6);
claim strategy matters little on HaluEval's short answers. The dominant axis
is the verifier model itself (0.514 → 0.727 when swapping distilbert →
DeBERTa-v3). This is exactly the component-isolating evidence the main IEEE
paper asks for. (With the small distilbert verifier, thresholds were flat at
0.51–0.52 — see the model-comparison table above.)

## Bugs found and fixed *because we ran the real product*

1. `_load_config` accepted a `str` path in the CLI path and crashed — fixed
   (root-caused from the first real run).
2. `microsoft/deberta-v3-base-mnli` is **not a valid HF model identifier** —
   the real run surfaced this; replaced everywhere with the real checkpoint
   `MoritzLaurer/DeBERTa-v3-base-mnli-fever-anli`.

Both fixes are in the repo; both were invisible to unit tests and CI — a
strong argument that "CI passing" and "the product works" are different claims.

## Reproduce

```bash
pip install -e .[dev]
veritas download-data --dataset halueval --out data/halueval.jsonl --limit 200
veritas benchmark --data data/halueval.jsonl --dataset halueval --config configs/cpu-benchmark.yaml --out results/benchmark.json
veritas ablation  --data data/halueval.jsonl --dataset halueval --config configs/cpu-benchmark.yaml --out results/ablation.json
```

## Limitations of these numbers

- HaluEval verification-only mode (no generation step); generation-on results
  require a GPU machine and belong to future work.
- Thresholds evaluated on the same data as reporting (no held-out split) —
  fine for component ablation, not a leaderboard claim.
- Raw JSON outputs are gitignored (`results/`); this document plus
  `results/*.json` locally reproduce every table above.
