"""Streamlit web app for RAG-Veritas. Launch with `veritas app`."""

from __future__ import annotations

import json
import os
import platform
import urllib.request
from importlib import metadata
from pathlib import Path

import streamlit as st
import yaml

from veritas.data.halueval import VeritasExample
from veritas.explain.render import highlight_answer
from veritas.pipeline import PipelineConfig, VeritasPipeline

DEFAULT_CONFIG = Path("configs/default.yaml")
USER_CONFIG = Path.home() / ".rag-veritas" / "ui-config.yaml"
REPO = "annagirimokshith7/rag-veritas"

GENERATOR_CHOICES = [
    "Qwen/Qwen2.5-3B-Instruct",
    "Qwen/Qwen2.5-1.5B-Instruct",
    "Qwen/Qwen2.5-7B-Instruct",
    "microsoft/Phi-3-mini-4k-instruct",
    "google/gemma-2-2b-it",
]
NLI_CHOICES = [
    "MoritzLaurer/DeBERTa-v3-base-mnli-fever-anli",
    "MoritzLaurer/DeBERTa-v3-large-mnli-fever-anli-ling-wanli",
    "microsoft/deberta-large-mnli",
]


def default_settings() -> dict:
    base = {}
    if DEFAULT_CONFIG.exists():
        base = yaml.safe_load(DEFAULT_CONFIG.read_text(encoding="utf-8")) or {}
    if USER_CONFIG.exists():
        saved = yaml.safe_load(USER_CONFIG.read_text(encoding="utf-8")) or {}
        for section, values in saved.items():
            base.setdefault(section, {}).update(values or {})
    base["generator"] = {"enabled": True, **(base.get("generator") or {})}
    return base


def save_settings(config: dict) -> None:
    USER_CONFIG.parent.mkdir(parents=True, exist_ok=True)
    USER_CONFIG.write_text(yaml.safe_dump(config, sort_keys=False), encoding="utf-8")


@st.cache_resource(show_spinner="Loading Veritas pipeline (downloads models on first run)...")
def build_pipeline(config_json: str) -> VeritasPipeline:
    return VeritasPipeline(PipelineConfig.from_dict(json.loads(config_json)))


def _version() -> str:
    try:
        return metadata.version("rag-veritas")
    except metadata.PackageNotFoundError:
        return "unknown"


@st.cache_data(ttl=600, show_spinner=False)
def latest_release() -> str | None:
    try:
        with urllib.request.urlopen(
            f"https://api.github.com/repos/{REPO}/releases/latest", timeout=10
        ) as r:
            return json.load(r).get("tag_name")
    except Exception:
        return None


def _pkg_version(name: str) -> str:
    try:
        return metadata.version(name)
    except metadata.PackageNotFoundError:
        return "MISSING"


def main() -> None:
    st.set_page_config(page_title="RAG-Veritas", page_icon="🔎", layout="wide")
    tab_audit, tab_settings, tab_dash, tab_problem = st.tabs(
        ["🔎 Audit", "⚙️ Settings", "📊 Dashboard", "📌 Problem & Solution"]
    )
    with tab_problem:
        render_problem_page()
    with tab_settings:
        render_settings_page()
    with tab_audit:
        render_audit_page()
    with tab_dash:
        render_dashboard_page()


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


def render_settings_page() -> None:
    st.title("⚙️ Settings")
    st.caption(
        "Every knob of the pipeline, editable here. Settings persist to "
        f"`{USER_CONFIG}` and are picked up by the Audit tab immediately."
    )

    settings = default_settings()
    gen = settings.get("generator", {}) or {}
    ret = settings.get("retriever", {}) or {}
    ver = settings.get("verifier", {}) or {}
    claims = settings.get("claims", {}) or {}

    st.subheader("🤖 Models")
    gen_model = st.selectbox(
        "Generator model (used to draft the answer)",
        GENERATOR_CHOICES + [gen.get("model_name", "")] + ["custom…"],
        index=GENERATOR_CHOICES.index(gen.get("model_name", GENERATOR_CHOICES[0]))
        if gen.get("model_name", GENERATOR_CHOICES[0]) in GENERATOR_CHOICES
        else 0,
        help="All defaults are ungated (no Hugging Face approval needed). Gated models such as meta-llama/* require an HF token and access approval.",
    )
    if gen_model == "custom…":
        gen_model = st.text_input("Custom generator model id", value=gen.get("model_name", ""))
    nli_model = st.selectbox(
        "NLI verifier model (checks each claim against evidence)",
        NLI_CHOICES + [ver.get("nli_model", "")],
        index=NLI_CHOICES.index(ver.get("nli_model", NLI_CHOICES[0]))
        if ver.get("nli_model", NLI_CHOICES[0]) in NLI_CHOICES
        else 0,
    )

    st.subheader("🔑 Hugging Face access")
    token = st.text_input(
        "HF token (only needed for gated models)",
        value=st.session_state.get("hf_token", ""),
        type="password",
        help="Create one at https://huggingface.co/settings/tokens. Kept in this browser session only — it is never written to disk.",
    )
    st.session_state["hf_token"] = token

    c1, c2 = st.columns(2)
    with c1:
        st.markdown("**Generation**")
        gen_enabled = st.toggle("Generate answers with the LLM", value=bool(gen.get("enabled", True)))
        load_4bit = st.toggle("4-bit quantization (lower VRAM)", value=bool(gen.get("load_in_4bit", True)))
        max_new = st.number_input("Max new tokens", 32, 2048, int(gen.get("max_new_tokens", 256)), 32)
        temperature = st.slider("Temperature", 0.0, 1.0, float(gen.get("temperature", 0.0)), 0.05)
    with c2:
        st.markdown("**Retrieval & verification**")
        retriever_type = st.selectbox("Retriever", ["bm25", "dense"], index=0 if ret.get("type", "bm25") == "bm25" else 1)
        top_k = st.slider("Top-k passages", 1, 20, int(ret.get("top_k", 5)))
        claim_strategy = st.selectbox("Claim decomposition", ["atomic", "sentence"], index=0 if claims.get("strategy", "atomic") == "atomic" else 1)
        batch_size = st.number_input("NLI batch size", 1, 128, int(ver.get("batch_size", 16)))

    st.markdown("**Verdict thresholds**")
    t1, t2, t3 = st.columns(3)
    support_th = t1.slider("Support threshold", 0.0, 1.0, float(ver.get("support_threshold", 0.5)), 0.05)
    refute_th = t2.slider("Refute threshold", 0.0, 1.0, float(ver.get("refute_threshold", 0.5)), 0.05)
    flag_th = t3.slider("Answer flag threshold", 0.0, 1.0, float(ver.get("answer_flag_threshold", 0.5)), 0.05)

    new_config = {
        "seed": int(settings.get("seed", 42)),
        "retriever": {"type": retriever_type, "dense_model": ret.get("dense_model", "sentence-transformers/all-MiniLM-L6-v2"), "top_k": int(top_k)},
        "generator": {
            "enabled": bool(gen_enabled),
            "model_name": gen_model,
            "load_in_4bit": bool(load_4bit),
            "max_new_tokens": int(max_new),
            "temperature": float(temperature),
        },
        "verifier": {
            "nli_model": nli_model,
            "batch_size": int(batch_size),
            "support_threshold": float(support_th),
            "refute_threshold": float(refute_th),
            "answer_flag_threshold": float(flag_th),
        },
        "claims": {"strategy": claim_strategy},
        "metrics": settings.get("metrics", {"baselines": ["rouge_l", "bertscore_disabled", "lexical_overlap"]}),
    }

    b1, b2, _ = st.columns([1, 1, 3])
    if b1.button("💾 Save settings", type="primary"):
        save_settings(new_config)
        st.success(f"Saved to {USER_CONFIG}")
    if b2.button("↩️ Reset to defaults"):
        if USER_CONFIG.exists():
            USER_CONFIG.unlink()
        st.cache_resource.clear()
        st.rerun()

    st.download_button(
        "⬇️ Export settings (YAML)",
        data=yaml.safe_dump(new_config, sort_keys=False),
        file_name="veritas-config.yaml",
        mime="application/x-yaml",
    )
    with st.expander("Effective configuration (YAML)"):
        st.code(yaml.safe_dump(new_config, sort_keys=False), language="yaml")


def render_audit_page() -> None:
    st.title("🔎 RAG-Veritas — claim-level hallucination audit")
    st.caption(
        "Every claim in the answer is checked against the evidence with an NLI "
        "verifier. Verdicts: ✅ supported, ❓ unverifiable, ❌ refuted."
    )

    if st.session_state.get("hf_token"):
        os.environ["HF_TOKEN"] = st.session_state["hf_token"]

    pipeline = build_pipeline(json.dumps(default_settings()))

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


def render_dashboard_page() -> None:
    st.title("📊 Dashboard")
    version = _version()
    latest = latest_release()

    c1, c2, c3 = st.columns(3)
    c1.metric("Installed version", version)
    c2.metric("Latest release", latest or "unavailable")
    if latest and version != "unknown" and version.lstrip("v") not in latest:
        c3.error("Update available", icon="⬆️")
        st.markdown(f"**[Download v{latest.lstrip('v')} here]({f'https://github.com/{REPO}/releases/tag/{latest}'})** — run the new `install.bat` / `install.sh` to update in place.")
    else:
        c3.success("Up to date", icon="✅")

    st.subheader("Environment")
    rows = {
        "Python": platform.python_version(),
        "OS": f"{platform.system()} {platform.release()}",
        "torch": _pkg_version("torch"),
        "transformers": _pkg_version("transformers"),
        "datasets": _pkg_version("datasets"),
        "streamlit": _pkg_version("streamlit"),
        "huggingface_hub": _pkg_version("huggingface_hub"),
        "rank_bm25": _pkg_version("rank_bm25"),
    }
    try:
        import torch

        gpu = f"{torch.cuda.get_device_name(0)} ({torch.cuda.get_device_properties(0).total_memory / 1e9:.1f} GB)" if torch.cuda.is_available() else "none — CPU mode"
        rows["GPU"] = gpu
    except Exception:
        rows["GPU"] = "torch not installed"

    st.dataframe(
        [{"component": k, "status": v} for k, v in rows.items()],
        hide_index=True,
        use_container_width=True,
    )

    st.subheader("Quick commands")
    st.code(
        "\n".join(
            [
                f"rag-veritas.bat doctor                      # environment check",
                f"rag-veritas.bat run-all --dataset halueval --limit 200",
                f"rag-veritas.bat eval --suite halueval",
                f"rag-veritas.bat ablation --dataset halueval --limit 100",
            ]
        ),
        language="bash",
    )

    st.subheader("Resources")
    st.markdown(
        "\n".join(
            [
                f"- **[Releases & downloads](https://github.com/{REPO}/releases)**",
                f"- **[Documentation](https://github.com/{REPO}#readme)**",
                f"- **[Benchmark results](https://github.com/{REPO}/blob/main/docs/RESULTS.md)**",
                f"- **[Report an issue](https://github.com/{REPO}/issues)**",
            ]
        )
    )


if __name__ == "__main__":
    main()
