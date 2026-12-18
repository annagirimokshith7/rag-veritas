# RAG-Veritas

**A modular, claim-level hallucination detection and verification product for
Retrieval-Augmented Generation (RAG) systems.**

---

## What problem is this project solving?

Large Language Models answer questions fluently — but **fluency is not truth**.
In RAG systems, the generated answer often contains claims that the retrieved
evidence does not support (or directly contradicts), and the user has no way to
tell which parts are trustworthy.

Our **main paper** — C. Woesle et al., *"A Systematic Literature Review of
Hallucinations in Large Language Models,"* **IEEE Access, vol. 13, 2025**
(a PRISMA-guided review of 125 peer-reviewed papers) — states three open gaps:

| # | Gap stated in the IEEE paper | What RAG-Veritas does |
|---|---|---|
| 1 | *"Existing evaluation metrics often fail to detect hallucinated content"* | Replaces answer-level scoring with **per-claim NLI verification**, benchmarked against the failing baselines |
| 2 | *"Build modular, cross-domain evaluation frameworks that isolate the contribution of individual mitigation components"* | Every pipeline stage is a **switchable config axis** with an automated ablation engine (`veritas ablation`) |
| 3 | *"Develop integrated reasoning-and-verification loops that pre-empt hallucinations"* | An **integrated verification loop**: answers are decomposed into atomic claims, each verified against the evidence before being trusted |

**What the user gets:** not just a score — an auditable verdict for **every
claim** in the answer: ✅ supported, ❓ unverifiable, ❌ refuted — each with the
exact evidence passage that produced it.

## What was actually measured (real runs, not claims)

On the public **HaluEval** benchmark (400 examples, CPU only, DeBERTa-v3 NLI):

- Veritas detection F1 **0.727** (accuracy 0.743) with a fixed threshold
- ROUGE baseline fails as the paper predicts (F1 0.313)
- On **RAGTruth** (long-form answers, 136 annotated spans): Veritas localizes
  **61% of real hallucination spans** at claim level, while answer-level
  detection fails for *any* method (F1 0.14) — empirically proving why
  claim-level auditing is required.

Full numbers and honest analysis: [Results](RESULTS.md).

## The architecture in one picture

```mermaid
flowchart LR
    Q[Question] --> R[Retriever\nBM25 / dense]
    R --> G[Generator\n4-bit local LLM]
    G --> C[Claim Decomposer\natomic / sentence]
    C --> V[NLI Verifier\nDeBERTa-v3 MNLI]
    E[Evidence passages] --> V
    V --> D[Verdict Engine\nsupported / refuted / unverifiable]
    D --> S[Hallucination Score + Flag]
    D --> X[Explainable Report\nevidence per claim]
    S --> M[Metrics vs baselines]
    M --> A[Ablation Engine]
```

## Quick start (3 commands)

[![Download Windows](https://img.shields.io/badge/Download-Windows-0078D6?logo=windows&logoColor=white)](https://github.com/annagirimokshith7/rag-veritas/releases/latest/download/install.bat)
[![Download Linux / macOS](https://img.shields.io/badge/Download-Linux%20%2F%20macOS-FCC624?logo=linux&logoColor=black)](https://github.com/annagirimokshith7/rag-veritas/releases/latest/download/install.sh)

**Or with one click:** download the file for your system above and run it —
it downloads the latest release, installs everything into a private virtual
environment (`~/rag-veritas` on Linux/macOS, `%USERPROFILE%\rag-veritas` on
Windows), and **starts the web app** automatically. Re-running it later
updates to the newest release.

Prefer to install from source?

```bash
pip install -e .
veritas doctor                          # environment check
veritas run-all --dataset halueval --limit 200   # end-to-end run with outputs
```

Open the **Installation** and **Run the product** pages in the Guide for the
complete walkthrough, or read [How to showcase it](SHOWCASE.md) to present this
project to evaluators.

## Product surfaces

| Surface | Command | What it gives |
|---|---|---|
| CLI audit | `veritas demo --question "..." --evidence "..."` | Per-claim verdicts in the terminal |
| Web app | `veritas app` | Streamlit UI: audit + Problem & Solution page |
| Full run | `veritas run-all` | `results/report.md` with metrics + explainable samples |
| Benchmarks | `veritas benchmark` / `veritas ablation` | JSON + Markdown outputs on HaluEval / RAGTruth |

## Repository map

- [Installation guide](guide/installation.md) — requirements, GPU notes, released wheel
- [Run the product](guide/usage.md) — every command explained step by step
- [How to showcase it](SHOWCASE.md) — pitch, demo script, viva Q&A, deck outline
- [Results](RESULTS.md) — all measured numbers and how to reproduce them
- [Academic report](REPORT.md) — method detail and hypothesis outcomes
- [Agent protocol](project/AGENTS.md) / [Handoff](project/HANDOFF.md) — multi-agent continuation
