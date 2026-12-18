# RAG-Veritas — Academic Report

## 1. Problem statement (source: the main IEEE paper)

The main paper — C. Woesle et al., *"A Systematic Literature Review of Hallucinations in
Large Language Models,"* IEEE Access, vol. 13, 2025 (PRISMA-guided review of 125 peer-reviewed
papers) — establishes three facts that define this project:

1. **Detection failure.** "Current models prioritize fluency and likelihood maximization over
   factual accuracy, and existing evaluation metrics often fail to detect hallucinated content."
   Fluency- and overlap-oriented metrics (ROUGE, BERTScore, lexical grounding) systematically
   miss hallucinated content.
2. **No modular evaluation.** The review's actionable priority: *"build modular, cross-domain
   evaluation frameworks that isolate the contribution of individual mitigation components and
   support ablation studies."* Existing mitigation stacks are evaluated end-to-end, hiding which
   component contributes what.
3. **No integrated verification loops.** The review's first priority: *"develop integrated
   reasoning-and-verification loops that pre-empt hallucinations,"* and notes that RAG
   *"incorporates external factual knowledge to support grounded outputs"* yet *"no approach has
   fully eliminated hallucinations in open-ended text generation."*

## 2. Contribution

RAG-Veritas answers all three points with one working system:

- **Claim-level verification loop.** Generated answers are decomposed into atomic claims; each
  claim is verified against every retrieved passage by a pretrained MNLI model
  (DeBERTa-v3-base-MNLI). Aggregation uses a noisy-OR support combination
  (support = 1 − ∏(1 − entailᵢ)) so a single strongly supporting passage suffices, and a max
  over contradiction probabilities drives refutation. Each claim receives a verdict:
  **supported / refuted / unverifiable**.
- **Answer-level scoring.** score = (refuted + 0.5·unverifiable) / total claims. Answers at or
  above a configurable threshold are flagged.
- **Component-isolating ablation harness.** Every axis — claim strategy (atomic vs sentence),
  retriever (BM25 vs dense), top-k, support threshold, generator on/off — is a single config
  switch; `scripts/run_ablation.py` flips one axis at a time and reports answer-level
  precision/recall/F1 per variant.
- **Metric-failure demonstration.** `scripts/run_benchmark.py` evaluates the same examples with
  baseline metrics (lexical overlap, ROUGE-L) and with Veritas, exposing where baselines fail —
  the review's finding (1).
- **Interpretability by construction.** Every verdict carries the evidence passage that produced
  it; `scripts/demo_app.py` renders per-claim verdicts with inline highlighting.

## 3. Method detail

### 3.1 Claim decomposition (`verify/claims.py`)
Two strategies: sentence split (baseline) and atomic decomposition (sentence split followed by
clause-boundary splitting at discourse connectives and marker pruning), producing self-contained
verifiable units. The strategy is an ablation axis.

### 3.2 NLI verification (`verify/nli.py`)
Pairs (evidence passage → claim) are classified by DeBERTa-MNLI into
entailment / contradiction / neutral probabilities. Per-claim aggregation across passages:
support via noisy-OR, refutation via max. Batched inference; CUDA when available, CPU otherwise.

### 3.3 Verdicts and scoring (`verify/verdicts.py`)
Rule thresholds on support/refute probabilities assign verdicts; the answer score weights
refuted claims 1.0 and unverifiable claims 0.5 (suspicious but uncontradicted).

### 3.4 Evaluation (`metrics/`)
- **Answer level:** flagging vs ground-truth hallucination labels (HaluEval pairs, RAGTruth
  span-derived labels) → accuracy/precision/recall/F1 + confusion counts.
- **Claim level (RAGTruth):** predicted non-supported claims matched to annotated hallucinated
  spans via token overlap → claim-level precision/recall/F1.
- **Baselines:** lexical overlap and ROUGE-L, thresholded at their means, evaluated with the
  same protocol for direct comparison.

## 4. Experimental protocol

- **Datasets:** HaluEval QA (right/hallucinated answer pairs); RAGTruth (hallucinated spans).
  Download with `scripts/download_data.py`.
- **Hardware:** developed for a laptop-class GPU (RTX 4050/4060, 4–6 GB VRAM); generation uses
  4-bit quantization of a 3B open LLM; the verification core runs on CPU or GPU.
- **Ablations:** claim strategy × retriever × top-k × support threshold (see §2).
- **Reporting:** `results/benchmark.json` and `results/ablation.json` contain all numbers;
  sample explainable reports are included for qualitative analysis.

## 5. Expected findings (to be filled after running on the user's machine)

The hypothesis table, stated before running (pre-registration style):

| Hypothesis | Basis in main paper |
|---|---|
| H1: Veritas answer-level F1 > thresholded lexical-overlap and ROUGE-L baselines | Metrics fail to detect hallucinated content (finding 1) |
| H2: Atomic claims outperform sentence-level claims on claim-level F1 | Modular framework priority (finding 2) |
| H3: Verdicts localize hallucinated spans in RAGTruth with usable recall | Verification-loop priority (finding 3) |

Run `scripts/run_benchmark.py` and `scripts/run_ablation.py` to test H1–H3 and record the
numbers here for the final submission.

## 6. Limitations

- Claim decomposition is heuristic; LLM-assisted decomposition is future work.
- The NLI verifier inherits MNLI domain biases; cross-domain evaluation on additional datasets
  is future work (the review itself calls for cross-domain benchmarking).
- Unverifiable claims are weighted 0.5 by design; sensitivity to this weight should be ablated.

## 7. References

See `docs/REFERENCES.md`.
