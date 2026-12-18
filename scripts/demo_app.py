"""Interactive demo: ask a question, get an answer with per-claim verdicts.

CLI mode:
    python scripts/demo_app.py --question "Who wrote Pride and Prejudice?" \
        --evidence "Pride and Prejudice is an 1813 novel by Jane Austen."

Streamlit mode (web UI with inline highlighting):
    streamlit run scripts/demo_app.py -- --ui
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

from veritas.data.halueval import VeritasExample  # noqa: E402
from veritas.pipeline import PipelineConfig, VeritasPipeline  # noqa: E402
from veritas.explain.render import highlight_answer, render_report  # noqa: E402


def build_pipeline(config_path: Path | None) -> VeritasPipeline:
    config_dict = {}
    if config_path and config_path.exists():
        import yaml

        config_dict = yaml.safe_load(config_path.read_text(encoding="utf-8")) or {}
    if "generator" in config_dict and config_dict["generator"] is not None:
        config_dict["generator"]["enabled"] = True
    else:
        config_dict["generator"] = {"enabled": True}
    return VeritasPipeline(PipelineConfig.from_dict(config_dict))


def run_cli(args: argparse.Namespace) -> None:
    pipeline = build_pipeline(args.config)
    example = VeritasExample(
        uid="demo",
        question=args.question,
        answer="",
        evidences=[e for e in args.evidence if e],
    )
    report, _ = pipeline.process_example(example)
    print(render_report(report))
    print("\nHighlighted answer:\n" + highlight_answer(report))


def run_streamlit() -> None:
    import streamlit as st

    st.set_page_config(page_title="RAG-Veritas", page_icon="🔎")
    st.title("🔎 RAG-Veritas — claim-level hallucination audit")
    st.caption("Every claim checked against evidence with an NLI verifier. "
               "Verdicts: [OK] supported, [?] unverifiable, [!!] refuted.")

    if "pipeline" not in st.session_state:
        st.session_state.pipeline = build_pipeline(Path("configs/default.yaml"))
    pipeline: VeritasPipeline = st.session_state.pipeline

    question = st.text_input("Question", "Who wrote Pride and Prejudice?")
    evidence = st.text_area(
        "Evidence passages (one per line)",
        "Pride and Prejudice is an 1813 novel by Jane Austen.",
    )
    if st.button("Audit answer"):
        passages = [line for line in evidence.splitlines() if line.strip()]
        example = VeritasExample(uid="demo", question=question, answer="", evidences=passages)
        with st.spinner("Retrieving, generating, verifying claims..."):
            report, _ = pipeline.process_example(example)
        st.metric("Hallucination score", f"{report.hallucination_score:.3f}",
                  delta="FLAGGED" if report.flagged else "OK")
        st.subheader("Highlighted answer")
        st.markdown(highlight_answer(report))
        st.subheader("Per-claim verdicts")
        for i, v in enumerate(report.claim_verdicts, 1):
            icon = {"supported": "✅", "refuted": "❌", "unverifiable": "❓"}[v.verdict]
            st.markdown(f"**[{i}] {icon} {v.verdict}** (support={v.support:.2f}, refute={v.refute:.2f}) — {v.claim}")
            if v.best_evidence_text:
                st.caption(f"evidence: {v.best_evidence_text[:300]}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ui", action="store_true", help="Launch the Streamlit UI")
    parser.add_argument("--question", type=str, default="Who wrote Pride and Prejudice?")
    parser.add_argument("--evidence", nargs="*", default=["Pride and Prejudice is an 1813 novel by Jane Austen."])
    parser.add_argument("--config", type=Path, default=REPO_ROOT / "configs" / "default.yaml")
    args = parser.parse_args()
    if args.ui:
        run_streamlit()
    else:
        run_cli(args)


if __name__ == "__main__":
    main()
