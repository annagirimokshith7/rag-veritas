# SHOWCASE.md — How to Present & Defend RAG-Veritas

A practical guide for presenting this project to evaluators, examiners, or in a
viva/demo session. Follow it top-to-bottom for a 10-minute presentation, or use
the individual sections as needed.

---

## 1. The 30-second pitch

> "Large Language Models answer questions fluently — but fluency is not truth.
> Our main IEEE Access 2025 paper, a systematic review of 125 studies on LLM
> hallucinations, states that existing metrics *fail to detect hallucinated
> content* and calls for modular verification frameworks. RAG-Veritas is our
> answer: a working product that decomposes a RAG system's answer into atomic
> claims, verifies **every claim** against the retrieved evidence with an NLI
> model, and outputs an auditable verdict — supported, unverifiable, or refuted
> — for each claim, with the exact evidence shown. We benchmarked it on the
> public HaluEval dataset and ran the component-isolating ablation study the
> paper asks for."

## 2. Problem → Solution mapping (memorize this table)

| Problem (from the IEEE paper) | Our implementation | Proof it works |
|---|---|---|
| Metrics fail to detect hallucinations | Claim-level NLI verification (DeBERTa-MNLI) | `results/benchmark.md` — Veritas F1 vs lexical-overlap/ROUGE baselines |
| No modular, component-isolating evaluation | Every pipeline stage is a config switch; automated ablation engine | `results/ablation.json` — one axis changed per variant |
| Need integrated verification loops | Integrated retrieve → generate → decompose → verify → verdict loop | `veritas demo` / web app — live per-claim audit with evidence spans |

## 3. Architecture (explain this diagram)

```mermaid
flowchart LR
    Q[Question] --> R[Retriever\nBM25 / dense]
    R --> G[Generator\n4-bit local LLM]
    G --> C[Claim Decomposer\natomic / sentence]
    C --> V[NLI Verifier\nDeBERTa-MNLI]
    E[Evidence passages] --> V
    V --> D[Verdict Engine\nsupported / refuted / unverifiable]
    D --> S[Hallucination Score + Flag]
    D --> X[Explainable Report\nevidence spans per claim]
    S --> M[Metrics\nanswer + claim level vs baselines]
    M --> A[Ablation Engine\none axis at a time]
```

Key talking points:
- **Noisy-OR aggregation** across evidence passages (`support = 1 − ∏(1 − entailᵢ)`):
  one strongly supporting passage is enough; refutation uses max contradiction.
- **Refuted claims weigh 1.0, unverifiable 0.5** in the answer-level score —
  defensible design choice, and it is ablatable.
- **Two public datasets**: HaluEval (right vs hallucinated answer pairs) and
  RAGTruth (hallucinated span annotations → claim-level metrics).

## 4. Live demo script (5 minutes, in this order)

1. `veritas doctor` — shows the environment check (proves it is a real product).
2. Web app: `veritas app` → open browser → show the **Problem & Solution** tab
   first, then the **Audit** tab.
3. Run a clean answer: question "Who wrote Pride and Prejudice?" with correct
   evidence → all claims ✅ supported, score ~0.
4. Run a poisoned answer: same question, evidence that does not mention the
   author → claims turn ❓/❌, answer flagged. **This is the wow moment.**
5. `results/report.md` — show the metric tables and one per-claim sample report.
6. `results/ablation.json` — show that changing one component changes measured
   performance (the paper's "modular evaluation" priority, fulfilled).

## 5. The evidence binder (what to show on GitHub)

| Evaluator asks | You open |
|---|---|
| "Is this real research or a demo?" | `docs/REPORT.md` + `docs/REFERENCES.md` (main paper + 10 supporting references) |
| "Did it actually run?" | `docs/RESULTS.md` (real numbers, real dataset, real model) + CI runs |
| "Is it engineered well?" | Green CI badge, 14 unit tests, pip-installable package, `pyproject.toml` |
| "What problem does it solve?" | Web app **Problem & Solution** tab + the table in section 2 above |
| "Was it hard / novel?" | `docs/REPORT.md` §2 (contribution) and §5 (pre-registered hypotheses) |
| "Who worked on it?" | `agents/ACTIVITY.log` (auditable work log) + git history |

## 6. Anticipated viva questions & answers

**Q: Why claim-level instead of answer-level classification?**
A: An answer mixes true and false statements. Answer-level labels hide this;
claim decomposition lets us localize *which* part hallucinated — that is what
RAGTruth's span annotations let us evaluate (claim-level P/R/F1).

**Q: Why NLI and not just an LLM judge?**
A: The IEEE review emphasizes interpretability and real-time efficiency. A
270M-parameter NLI model is fast, cheap, deterministic, and its decision is
traceable to specific evidence — an LLM judge is another black box.

**Q: What is the noisy-OR for?**
A: Evidence is split into passages; a claim may be supported across several.
Noisy-OR combines per-passage entailment so partial support accumulates, while
refutation takes the max contradiction — one refuting passage vetoes.

**Q: What are the limitations? (say this before they ask)**
A: (1) Heuristic claim decomposition — LLM-assisted decomposition is future
work; (2) the NLI model inherits MNLI domain biases; (3) the unverifiable
weight (0.5) is a design constant we ablate the threshold around. All three are
stated in `docs/REPORT.md` §6.

**Q: How do you know your numbers are honest?**
A: Hypotheses H1–H3 were pre-registered in `docs/REPORT.md` §5 *before*
running; the benchmark script is deterministic (seeded); CI runs the test
suite on every push; all raw metrics are committed as JSON.

## 7. Presentation deck outline (8 slides)

1. Title + main IEEE paper (IEEE Access 2025, 125-paper PRISMA review)
2. The problem: hallucination + the review's 3 open gaps
3. Architecture diagram (section 3)
4. What is new: claim-level verdicts + evidence attribution
5. Datasets & metrics (HaluEval, RAGTruth, baselines)
6. Results (from `docs/RESULTS.md`)
7. Ablation study table
8. Live demo + repository tour
