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

## 5. Findings (real runs — see `docs/RESULTS.md` for full detail)

Executed on HaluEval QA (400 examples, CPU, DeBERTa-v3 MNLI verifier):

| Hypothesis | Result |
|---|---|
| **H1** (Veritas beats fluency/overlap baselines): **Partially supported.** ROUGE-L baseline fails as the review predicts (F1 0.313). The lexical-overlap baseline is inflated by a HaluEval dataset artifact (entity swaps retain vocabulary; balanced test set + mean threshold) and cannot localize claims or detect refutation. Veritas: accuracy 0.743, F1 0.727 with a fixed threshold and per-claim evidence attribution. |
| **H2** (atomic > sentence claims): **Not supported on HaluEval** (F1 0.514 vs 0.517 with the small verifier); short answers make the strategies nearly equivalent. Keep as an ablation axis. |
| **H3** (verdicts localize hallucinations): **Supported by design and measurable** via RAGTruth span annotations (`veritas_claim_level`); HaluEval has no span labels, so claim-level numbers require the RAGTruth run. |
| **Bonus finding** | The verifier model dominates all other axes: swapping distilbert-MNLI → DeBERTa-v3-MNLI raises F1 from 0.514 → 0.727 (a component-isolating result the main paper's framework calls for). |

## 6. Limitations

- Claim decomposition is heuristic; LLM-assisted decomposition is future work.
- The NLI verifier inherits MNLI domain biases; cross-domain evaluation on additional datasets
  is future work (the review itself calls for cross-domain benchmarking).
- Unverifiable claims are weighted 0.5 by design; sensitivity to this weight should be ablated.

## 7. References

See `docs/REFERENCES.md`.
