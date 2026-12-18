"""Streamlit web app for RAG-Veritas. Launch with `veritas app`."""

from __future__ import annotations

from pathlib import Path

import streamlit as st

from veritas.data.halueval import VeritasExample
from veritas.explain.render import highlight_answer
from veritas.pipeline import PipelineConfig, VeritasPipeline

DEFAULT_CONFIG = Path("configs/default.yaml")


@st.cache_resource(show_spinner="Loading Veritas pipeline (downloads models on first run)...")
def build_pipeline(config_path: str | None = None) -> VeritasPipeline:
    config_dict = {}
    if config_path and Path(config_path).exists():
        import yaml

        config_dict = yaml.safe_load(Path(config_path).read_text(encoding="utf-8")) or {}
    config_dict["generator"] = {"enabled": True, **(config_dict.get("generator") or {})}
    return VeritasPipeline(PipelineConfig.from_dict(config_dict))


def main() -> None:
    st.set_page_config(page_title="RAG-Veritas", page_icon="🔎", layout="wide")
    tab_audit, tab_problem = st.tabs(["🔎 Audit", "📌 Problem & Solution"])

    with tab_problem:
        render_problem_page()
    with tab_audit:
        render_audit_page()


def render_problem_page() -> None:
    """What problem this product solves — for evaluators and reviewers."""
    st.header("The problem: LLMs state falsehoods fluently, and nothing checks them")
    st.markdown(
        """
Retrieval-Augmented Generation (RAG) systems answer questions by generating text
with a language model grounded on retrieved documents. The failure mode is
**hallucination**: the answer contains claims that the evidence does not support
— or directly contradicts — while sounding completely fluent and confident.

**The main IEEE paper establishing this problem** (C. Woesle et al., *"A
Systematic Literature Review of Hallucinations in Large Language Models,"*
IEEE Access, vol. 13, 2025 — PRISMA review of 125 peer-reviewed papers) states
three open gaps:

| # | Gap stated in the IEEE paper | What RAG-Veritas does about it |
|---|---|---|
| 1 | *"Existing evaluation metrics often fail to detect hallucinated content"* — fluency/overlap metrics (ROUGE, BERTScore, lexical grounding) miss hallucinations | Replaces answer-level scoring with **per-claim NLI verification**; benchmarked side-by-side against the failing baseline metrics |
| 2 | *"Build modular, cross-domain evaluation frameworks that isolate the contribution of individual mitigation components"* | **Every component is an isolated, switchable axis** (claim strategy, retriever, top-k, thresholds) with an automated ablation study (`veritas ablation`) |
| 3 | *"Develop integrated reasoning-and-verification loops that pre-empt hallucinations"* | An **integrated verification loop**: answers are decomposed into atomic claims and each claim is entailed/refuted against the retrieved evidence before being trusted |

**What the user gets:** not just a score, but an auditable verdict —
✅ supported / ❓ unverifiable / ❌ refuted — for every claim in the answer,
each with the exact evidence passage that produced it. The system is
interpretable by construction and ships with datasets (HaluEval, RAGTruth),
metrics, an ablation engine, a CLI, and this web app.
"""
    )
    st.info(
        "**One-line summary for evaluators:** RAG-Veritas turns a black-box RAG "
        "answer into a per-claim, evidence-checked audit, directly implementing "
        "the three open priorities of the IEEE Access 2025 systematic review on "
        "LLM hallucinations.",
        icon="📌",
    )


def render_audit_page() -> None:
    st.title("🔎 RAG-Veritas — claim-level hallucination audit")
    st.caption(
        "Every claim in the answer is checked against the evidence with an NLI "
        "verifier. Verdicts: ✅ supported, ❓ unverifiable, ❌ refuted."
    )

    pipeline = build_pipeline(str(DEFAULT_CONFIG))

    question = st.text_input("Question", "Who wrote Pride and Prejudice?")
    evidence = st.text_area(
        "Evidence passages (one per line)",
        "Pride and Prejudice is an 1813 novel by Jane Austen.",
    )

    if st.button("Audit answer", type="primary"):
        passages = [line for line in evidence.splitlines() if line.strip()]
        example = VeritasExample(uid="demo", question=question, answer="", evidences=passages)
        with st.spinner("Retrieving, generating, and verifying claims..."):
            report, _ = pipeline.process_example(example)

        st.metric(
            "Hallucination score",
            f"{report.hallucination_score:.3f}",
            delta="FLAGGED" if report.flagged else "OK",
            delta_color="inverse",
        )
        st.subheader("Highlighted answer")
        st.markdown(highlight_answer(report))
        st.subheader("Per-claim verdicts")
        for i, v in enumerate(report.claim_verdicts, 1):
            icon = {"supported": "✅", "refuted": "❌", "unverifiable": "❓"}[v.verdict]
            st.markdown(
                f"**[{i}] {icon} {v.verdict}** (support={v.support:.2f}, refute={v.refute:.2f}) — {v.claim}"
            )
            if v.best_evidence_text:
                st.caption(f"evidence: {v.best_evidence_text[:300]}")


if __name__ == "__main__":
    main()
