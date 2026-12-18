"""Streamlit web app for RAG-Veritas. Launch with `veritas app`."""

from __future__ import annotations

from pathlib import Path

import streamlit as st

from .data.halueval import VeritasExample
from .explain.render import highlight_answer
from .pipeline import PipelineConfig, VeritasPipeline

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
    st.set_page_config(page_title="RAG-Veritas", page_icon="🔎")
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
