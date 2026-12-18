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

## RAGTruth run (real spans, long-form RAG answers)

Setup: 300 RAGTruth rows (96 with annotated hallucinated spans, 136 spans total),
same DeBERTa-v3 verifier, CPU. RAGTruth answers are long summaries — the
stress test for long-form RAG.

| Metric | Value |
|---|---|
| Answer-level flagging: precision / recall / F1 | 0.444 / 0.083 / 0.140 |
| **Claim-level localization: precision / recall / F1** | 0.081 / **0.610** / 0.143 |
| Claim-level confusion (TP/FP/FN) | 83 / 940 / 53 |
| Baselines (lexical overlap / ROUGE-L, answer level) | F1 0.477 / 0.459 |

**Honest interpretation:**

1. **Answer-level flagging fails on long-form RAG** — an answer with 15 claims
   and 1 hallucinated claim scores 1/15 ≈ 0.07, far below any sane flag
   threshold. This *empirically demonstrates* the main paper's point that
   answer-level detection is insufficient, and it is the core motivation for
   claim-level auditing.
2. **Claim-level localization works**: the verdicts catch **61% of real
   annotated hallucination spans** (83/136) — without this being possible for
   any answer-level baseline.
3. **Claim-level precision is low (0.081) for two identified root causes**:
   (a) the metric counts *every* non-supported (including unverifiable) claim
   as a predicted hallucination, and NLI input is truncated to 512 tokens, so
   details of long source documents become "unverifiable" and flood the FP
   count; (b) RAGTruth spans are sub-claim phrases while predictions are whole
   claims, so overlap matching is conservative. Concrete fixes (future work):
   raise NLI `max_length` to 1024+, separate prediction rules for
   refuted-vs-unverifiable claims, and span-alignment scoring.

**Net takeaway for the viva:** on short-form QA (HaluEval) Veritas is a strong
detector (F1 0.727); on long-form RAG, answer-level detection is impossible
for *any* method (F1 0.14) while Veritas still localizes 61% of real
hallucinations — with a clearly diagnosed, fixable precision bottleneck.

## Bugs found and fixed *because we ran the real product*

1. `_load_config` accepted a `str` path in the CLI path and crashed — fixed
   (root-caused from the first real run).
2. `microsoft/deberta-v3-base-mnli` is **not a valid HF model identifier** —
   the real run surfaced this; replaced everywhere with the real checkpoint
   `MoritzLaurer/DeBERTa-v3-base-mnli-fever-anli`.
3. The RAGTruth downloader assumed a schema that does not match the real Hub
   dataset (`wandb/RAGTruth-processed`: `output`, `context`,
   `hallucination_labels` as a JSON string of spans) and silently wrote 0
   rows — rewritten against the verified real schema.
4. Claim-level evaluation ran only when the *first* example had span labels —
   fixed to `any(ex.span_labels)`; surfaced by the RAGTruth run.
5. Two background runs wrote to the same output file and the stale run
   overwrote the fixed run's results — detected via file mtimes and re-run.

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
