# HANDOFF.md — Project State & Continuation File

> **THE ONE-LINE IMPORTATION** — paste this single line into any AI to continue
> this project with full context:
>
> ```
> Clone/read the repository https://github.com/annagirimokshith7/rag-veritas and strictly follow AGENTS.md, then read HANDOFF.md (this file) and continue the work from its "Next actions" section, logging everything to agents/ACTIVITY.log per the protocol.
> ```

---

## What this project is

**RAG-Veritas** — a claim-level hallucination detection and verification product
for Retrieval-Augmented Generation (RAG) systems. Given a question and evidence
passages, it retrieves context, generates an answer with a local LLM, decomposes
the answer into atomic claims, verifies every claim against the evidence with an
NLI model, and outputs per-claim verdicts (supported / refuted / unverifiable),
an answer-level hallucination score, and human-readable reports.

**Main academic paper (the problem source):** C. Woesle et al., *"A Systematic
Literature Review of Hallucinations in Large Language Models,"* IEEE Access,
vol. 13, 2025 (IEEE Xplore doc 11132297, open access). Every component maps to a
stated gap of that review — see `docs/REPORT.md` for the point-to-point mapping.

## Current state (all merged to `main`, CI green)

| Component | Status | Where |
|---|---|---|
| Core pipeline (retriever → generator → claims → NLI → verdicts) | done | `src/veritas/pipeline.py` |
| Data loaders (HaluEval, RAGTruth) | done | `src/veritas/data/` |
| Downloaders | done | `src/veritas/data_download.py` |
| NLI verifier (DeBERTa-MNLI) | done | `src/veritas/verify/nli.py` |
| Claim decomposition (atomic/sentence) | done | `src/veritas/verify/claims.py` |
| Metrics + baselines | done | `src/veritas/metrics/` |
| Ablation study engine | done | `src/veritas/ablation.py` |
| Installable CLI product (`veritas` command) | done | `src/veritas/cli.py` |
| Streamlit web app | done | `src/veritas/app.py` (`veritas app`) |
| Markdown report generator | done | `src/veritas/report.py` |
| Tests (unit, no model downloads) | done, green | `tests/` |
| CI (compile + pytest -v + doctor, py3.10/3.12) | done, green | `.github/workflows/ci.yml` |
| Multi-agent coordination protocol | done | `AGENTS.md`, `agents/` |

## How to run the product (real models, on a machine with a GPU)

```bash
pip install -e .            # or: pip install -e ".[dense]" for dense retrieval
veritas doctor              # environment check with visible output
veritas run-all --dataset halueval --limit 200
```

`veritas run-all` downloads the dataset, runs the benchmark and the ablation
study, and writes visible outputs to `results/`:
`benchmark.json`, `benchmark.md`, `ablation.json`, and **`report.md`** — the
human-readable report with metric tables and per-claim explainable sample
reports. Other commands: `veritas benchmark`, `veritas ablation`,
`veritas demo --question "..." --evidence "..."`, `veritas app` (web UI).

Hardware note: 4-bit quantized 3B generator + DeBERTa verifier fits a laptop
GPU (RTX 4050/4060, 4–6 GB VRAM). Set `generator.enabled: true` in
`configs/default.yaml` (the web app enables it automatically).

## Known issues / past incidents (do not repeat)

1. **gitignore pattern `data/`** once excluded the source package
   `src/veritas/data/` from the commit (CI caught it). It is now root-anchored
   (`/data/`). Never add unanchored directory patterns again.
2. PRs start as drafts — must be marked ready (`gh pr ready`) before merging.

## Next actions (priority order)

1. **Run the product on a GPU machine** with `veritas run-all --dataset halueval --limit 200`
   and record real numbers into the hypothesis table in `docs/REPORT.md` (H1–H3).
2. **RAGTruth claim-level evaluation**: `veritas run-all --dataset ragtruth`
   to exercise span-level metrics (`veritas_claim_level`).
3. **Extend ablation axes** in `src/veritas/ablation.py` (e.g., NLI model swap).
4. Optional: dense retriever comparisons (needs `pip install ".[dense]"`).

## Protocol reminder

`AGENTS.md` is mandatory reading before any work: claim locks, append-only
activity log, branch + PR workflow, revert-on-damage.
