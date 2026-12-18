"""Streamlit web app for RAG-Veritas. Launch with `veritas app`."""

from __future__ import annotations

import json
import os
import platform
import subprocess
import sys
import time
import urllib.request
from importlib import metadata
from pathlib import Path

import pandas as pd
import streamlit as st
import yaml

from veritas.data.halueval import VeritasExample
from veritas.explain.render import highlight_answer
from veritas.pdf_report import render_pdf
from veritas.pipeline import PipelineConfig, VeritasPipeline
from veritas.explain.attribution import attribute
from veritas.rag.knowledge_base import KnowledgeBase
from veritas.rag.web_evidence import gather_evidence
from veritas import store as audit_store

DEFAULT_CONFIG = Path("configs/default.yaml")
USER_CONFIG = Path.home() / ".rag-veritas" / "ui-config.yaml"
REPO = "annagirimokshith7/rag-veritas"

BACKENDS = {
    "local (transformers, downloads model)": "local",
    "OpenAI-compatible API (OpenAI, Gemini, Groq, Mistral, Ollama, vLLM, ...)": "openai",
}
API_PRESETS = {
    "OpenAI": ("https://api.openai.com/v1", "gpt-4o-mini"),
    "Google Gemini": ("https://generativelanguage.googleapis.com/v1beta/openai", "gemini-2.0-flash"),
    "Groq": ("https://api.groq.com/openai/v1", "llama-3.3-70b-versatile"),
    "Mistral": ("https://api.mistral.ai/v1", "mistral-small-latest"),
    "Together": ("https://api.together.xyz/v1", "meta-llama/Llama-3.3-70B-Instruct-Turbo"),
    "Ollama (local)": ("http://localhost:11434/v1", "qwen2.5:3b"),
    "Kilo Code (free, no API key)": ("https://api.kilo.ai/api/gateway", "kilo-auto/free"),
    "Custom": ("", ""),
}
LOCAL_MODELS = [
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
    "MoritzLaurer/mDeBERTa-v3-base-xnli-multilingual-nli-2mil7",
]
NLI_HELP = {
    "MoritzLaurer/mDeBERTa-v3-base-xnli-multilingual-nli-2mil7": "multilingual — use for non-English documents (100+ languages via XNLI)",
}


def default_settings() -> dict:
    base = {}
    if DEFAULT_CONFIG.exists():
        base = yaml.safe_load(DEFAULT_CONFIG.read_text(encoding="utf-8")) or {}
    if USER_CONFIG.exists():
        saved = yaml.safe_load(USER_CONFIG.read_text(encoding="utf-8")) or {}
        for section, values in saved.items():
            if isinstance(values, dict):
                base.setdefault(section, {}).update(values)
            else:
                base[section] = values
    base["generator"] = {"enabled": True, **(base.get("generator") or {})}
    return base


def save_settings(config: dict) -> None:
    USER_CONFIG.parent.mkdir(parents=True, exist_ok=True)
    USER_CONFIG.write_text(yaml.safe_dump(config, sort_keys=False), encoding="utf-8")


def get_kb() -> KnowledgeBase:
    if "kb" not in st.session_state:
        st.session_state.kb = KnowledgeBase()
    return st.session_state.kb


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


def _restart_app() -> None:
    """Replace this process with a fresh Streamlit run so updated code loads.

    The browser tab reconnects to the same port automatically, so the page
    comes back on its own with the new version.
    """
    app_path = Path(__file__).resolve()
    port = os.environ.get("VERITAS_PORT", "8501")
    try:
        os.execv(
            sys.executable,
            [
                sys.executable,
                "-m",
                "streamlit",
                "run",
                str(app_path),
                "--server.port",
                port,
                "--server.headless",
                "true",
            ],
        )
    except OSError:
        st.rerun()


def _history() -> list[dict]:
    if "history" not in st.session_state:
        st.session_state.history = []
    return st.session_state.history


def main() -> None:
    st.set_page_config(page_title="RAG-Veritas", page_icon="🔎", layout="wide")
    tabs = st.tabs(
        [
            "🔎 Audit",
            "🗂️ Batch audit",
            "📚 Knowledge Base",
            "⚙️ Settings",
            "📊 Dashboard",
            "📌 Problem & Solution",
        ]
    )
    with tabs[0]:
        render_audit_page()
    with tabs[1]:
        render_batch_page()
    with tabs[2]:
        render_kb_page()
    with tabs[3]:
        render_settings_page()
    with tabs[4]:
        render_dashboard_page()
    with tabs[5]:
        render_problem_page()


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
        f"`{USER_CONFIG}` and are picked up by the other tabs immediately."
    )

    settings = default_settings()
    gen = settings.get("generator", {}) or {}
    ret = settings.get("retriever", {}) or {}
    ver = settings.get("verifier", {}) or {}
    claims = settings.get("claims", {}) or {}

    st.subheader("🧠 Answer generation")
    backend_label = st.selectbox(
        "Generation backend",
        list(BACKENDS),
        index=1 if gen.get("backend") == "openai" else 0,
        help="local downloads an open model and runs it on your GPU/CPU. openai calls any OpenAI-compatible chat API — OpenAI, Google Gemini, Groq, Mistral, Together, a local Ollama, vLLM, and most other providers.",
    )
    backend = BACKENDS[backend_label]
    if backend == "openai":
        saved_base = gen.get("api_base") or ""
        saved_model = gen.get("model_name") or ""
        provider_default = 0
        for i, (_name, (base, _model)) in enumerate(API_PRESETS.items()):
            if base and saved_base.rstrip("/") == base.rstrip("/"):
                provider_default = i
                break
        provider = st.selectbox(
            "Provider preset",
            list(API_PRESETS),
            index=provider_default,
            key="provider_preset",
            help="Picking a preset fills the base URL and model name; you can still edit both.",
        )
        default_base, default_model = API_PRESETS[provider]
        if "cfg_api_base" not in st.session_state:
            st.session_state.cfg_api_base = saved_base or default_base
        if "cfg_api_model" not in st.session_state:
            st.session_state.cfg_api_model = saved_model or default_model
        if st.session_state.get("last_provider") != provider:
            st.session_state.cfg_api_base = default_base
            st.session_state.cfg_api_model = default_model
            st.session_state.last_provider = provider
        api_base = st.text_input("API base URL", key="cfg_api_base")
        api_model = st.text_input("Model name", key="cfg_api_model")
        api_key = st.text_input(
            "API key",
            value=st.session_state.get("api_key", ""),
            type="password",
            help="Sent as a Bearer token to the API base URL. Kept in this browser session only — never written to disk. You can also set the VERITAS_API_KEY or OPENAI_API_KEY environment variable.",
        )
        st.session_state.api_key = api_key
        gen_model, load_4bit = api_model, False
    else:
        api_base, api_key = None, None
        gen_model = st.selectbox(
            "Local model (downloaded from Hugging Face, ungated)",
            LOCAL_MODELS + [gen.get("model_name", "")],
            index=LOCAL_MODELS.index(gen.get("model_name", LOCAL_MODELS[0]))
            if gen.get("model_name", LOCAL_MODELS[0]) in LOCAL_MODELS
            else 0,
        )
        load_4bit = st.toggle("4-bit quantization (lower VRAM, needs a GPU)", value=bool(gen.get("load_in_4bit", True)))
        hf_token = st.text_input(
            "Hugging Face token (only for gated models)",
            value=st.session_state.get("hf_token", ""),
            type="password",
        )
        st.session_state.hf_token = hf_token

    st.subheader("🔧 Pipeline")
    c1, c2 = st.columns(2)
    with c1:
        gen_enabled = st.toggle("Generate answers with the LLM", value=bool(gen.get("enabled", True)))
        max_new = st.number_input("Max new tokens", 32, 2048, int(gen.get("max_new_tokens", 256)), 32)
        temperature = st.slider("Temperature", 0.0, 1.0, float(gen.get("temperature", 0.0)), 0.05)
    with c2:
        retriever_type = st.selectbox("Retriever", ["bm25", "dense"], index=0 if ret.get("type", "bm25") == "bm25" else 1)
        top_k = st.slider("Top-k passages", 1, 20, int(ret.get("top_k", 5)))
        claim_strategy = st.selectbox("Claim decomposition", ["atomic", "sentence"], index=0 if claims.get("strategy", "atomic") == "atomic" else 1)
        batch_size = st.number_input("NLI batch size", 1, 128, int(ver.get("batch_size", 16)))

    st.subheader("🎚️ Verdict thresholds")
    t1, t2, t3 = st.columns(3)
    support_th = t1.slider("Support threshold", 0.0, 1.0, float(ver.get("support_threshold", 0.5)), 0.05)
    refute_th = t2.slider("Refute threshold", 0.0, 1.0, float(ver.get("refute_threshold", 0.5)), 0.05)
    flag_th = t3.slider("Answer flag threshold", 0.0, 1.0, float(ver.get("answer_flag_threshold", 0.5)), 0.05)

    new_config = {
        "seed": int(settings.get("seed", 42)),
        "retriever": {"type": retriever_type, "dense_model": ret.get("dense_model", "sentence-transformers/all-MiniLM-L6-v2"), "top_k": int(top_k)},
        "generator": {
            "enabled": bool(gen_enabled),
            "backend": backend,
            "model_name": gen_model,
            "api_base": api_base,
            "load_in_4bit": bool(load_4bit),
            "max_new_tokens": int(max_new),
            "temperature": float(temperature),
        },
        "verifier": {
            "nli_model": st.session_state.get("nli_model", ver.get("nli_model", NLI_CHOICES[0])),
            "batch_size": int(batch_size),
            "support_threshold": float(support_th),
            "refute_threshold": float(refute_th),
            "answer_flag_threshold": float(flag_th),
        },
        "claims": {"strategy": claim_strategy},
        "metrics": settings.get("metrics", {"baselines": ["rouge_l", "bertscore_disabled", "lexical_overlap"]}),
    }
    st.session_state.pending_config = new_config

    st.subheader("🔬 Verification model")
    nli_default = ver.get("nli_model", NLI_CHOICES[0])
    nli_model = st.selectbox(
        "NLI verifier model",
        NLI_CHOICES,
        index=NLI_CHOICES.index(nli_default) if nli_default in NLI_CHOICES else 0,
        help=NLI_HELP.get(nli_default, "runs locally on your CPU/GPU; no API key needed"),
    )
    st.session_state.pending_config["verifier"]["nli_model"] = nli_model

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


def _effective_config() -> dict:
    cfg = st.session_state.get("pending_config") or default_settings()
    cfg.setdefault("generator", {})
    if st.session_state.get("hf_token"):
        os.environ["HF_TOKEN"] = st.session_state.hf_token
    if st.session_state.get("api_key"):
        cfg["generator"]["api_key"] = st.session_state.api_key
    return cfg


def _run_audit(question: str, answer: str, passages: list[str], uid: str) -> dict:
    pipeline = build_pipeline(json.dumps(_effective_config()))
    example = VeritasExample(uid=uid, question=question, answer=answer, evidences=passages)
    report, _ = pipeline.process_example(example)
    entry = {
        "time": time.strftime("%H:%M:%S"),
        "question": question,
        "answer": report.answer,
        "score": round(report.hallucination_score, 4),
        "flagged": report.flagged,
        "claims": len(report.claim_verdicts),
        "supported": sum(1 for v in report.claim_verdicts if v.verdict == "supported"),
        "partial": sum(1 for v in report.claim_verdicts if v.verdict == "partially supported"),
        "refuted": sum(1 for v in report.claim_verdicts if v.verdict == "refuted"),
        "unverifiable": sum(1 for v in report.claim_verdicts if v.verdict == "unverifiable"),
        "_report": report,
    }
    entry["id"] = audit_store.save_report(report)
    _history().insert(0, entry)
    return entry


def render_audit_page() -> None:
    st.title("🔎 RAG-Veritas — claim-level hallucination audit")
    st.caption(
        "Every claim in the answer is checked against the evidence with an NLI "
        "verifier. Verdicts: ✅ supported, ❓ unverifiable, ❌ refuted."
    )

    kb = get_kb()
    use_kb = st.toggle(
        f"Retrieve evidence from my Knowledge Base ({len(kb.chunks)} chunks)",
        value=len(kb.chunks) > 0,
        disabled=len(kb.chunks) == 0,
        help="Enable in the Knowledge Base tab by uploading TXT/MD/PDF documents.",
    )
    fact_check = st.toggle(
        "🌐 Fact-check mode — also verify against independent outside evidence",
        value=False,
        help="Fetches independent evidence for the question from Wikipedia (always, no API key) "
        "and DuckDuckGo web search (if the optional 'web' extra is installed), so claims that "
        "match false or planted evidence get exposed by contradiction with the outside world.",
    )

    question = st.text_input("Question", "Who wrote Pride and Prejudice?")
    kb_passages: list[str] = []
    if use_kb and question.strip():
        kb_passages = kb.retrieve(question, int((_effective_config().get("retriever") or {}).get("top_k", 5)))
        if kb_passages:
            with st.expander(f"📚 {len(kb_passages)} passages retrieved from your documents", expanded=False):
                for i, p in enumerate(kb_passages, 1):
                    st.markdown(f"**[{i}]** {p[:400]}")

    evidence = st.text_area(
        "Evidence passages (one per line)",
        "Pride and Prejudice is an 1813 novel by Jane Austen.",
        help="Ignored while Knowledge Base retrieval is ON.",
    )
    passages = kb_passages if (use_kb and kb_passages) else [line for line in evidence.splitlines() if line.strip()]
    custom_answer = st.text_area("Answer to audit (leave empty to let the LLM generate it)", height=80)

    if st.button("Audit answer", type="primary"):
        if fact_check:
            with st.spinner("Fetching independent evidence (Wikipedia / web)..."):
                try:
                    web_ev = gather_evidence(question, k=3, use_web=True)
                except Exception:
                    web_ev = []
            if web_ev:
                st.info(f"🌐 Added {len(web_ev)} independent evidence passage(s) from the web.")
                passages = passages + web_ev
            else:
                st.warning("No independent evidence found — auditing against the provided passages only.")
        if not passages:
            st.error("No evidence passages available.")
        else:
            with st.spinner("Retrieving, generating, and verifying claims..."):
                try:
                    entry = _run_audit(question, custom_answer.strip(), passages, uid="ui")
                except Exception as e:
                    st.error(
                        f"Audit failed: {e}\n\nCheck Settings (model, API base URL/key) or your "
                        "internet connection, then try again."
                    )
                    st.stop()
                st.session_state.last_question = question
            _show_report(entry["_report"])

    render_history()


def _show_report(report) -> None:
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
        icon = {"supported": "✅", "partially supported": "🟡", "refuted": "❌", "unverifiable": "❓"}[v.verdict]
        st.markdown(
            f"**[{i}] {icon} {v.verdict}** — support **{v.support * 100:.0f}%**, refutation {v.refute * 100:.0f}% — {v.claim}"
        )
        if v.verdict == "unverifiable" and v.support < 0.2:
            st.caption("⚠️ low evidence found for this claim")
        if v.best_evidence_text:
            st.caption(f"evidence: {v.best_evidence_text[:300]}")

    sections = [
        ("Answer", [report.answer or "(generated)"]),
        ("Question", [report.question]),
        (
            "Per-claim verdicts",
            [
                f"[{i}] {v.verdict} (support={v.support:.2f}, refute={v.refute:.2f}): {v.claim}\n   evidence: {(v.best_evidence_text or '')[:200]}"
                for i, v in enumerate(report.claim_verdicts, 1)
            ],
        ),
        ("Result", [f"hallucination_score={report.hallucination_score:.4f}", f"flagged={report.flagged}"]),
    ]
    kb = get_kb()
    with st.expander("📎 Citation / attribution — exact evidence sentence per claim"):
        for i, v in enumerate(report.claim_verdicts, 1):
            if not v.best_evidence_text:
                st.markdown(f"**[{i}]** no evidence passage for this claim")
                continue
            sentence, source = attribute(v.claim, v.best_evidence_text, kb)
            shown = f" — 📄 `{source}`" if source else ""
            st.markdown(f"**[{i}]** “{sentence}”{shown}")

    pdf_bytes = render_pdf("RAG-Veritas Audit Report", sections)
    st.download_button(
        "⬇️ Download report (PDF)",
        data=pdf_bytes,
        file_name=f"veritas-audit-{report.uid}.pdf",
        mime="application/pdf",
    )


def _history_csv(entries: list[dict]) -> bytes:
    rows = [{k: v for k, v in e.items() if not k.startswith("_")} for e in entries]
    return pd.DataFrame(rows).to_csv(index=False).encode("utf-8")


def render_history() -> None:
    entries = _history() or audit_store.list_audits()
    if not entries:
        return
    st.subheader("🕘 Audit history (persisted — survives restarts)")
    st.dataframe(
        [{k: v for k, v in e.items() if not k.startswith("_")} for e in entries],
        hide_index=True,
        use_container_width=True,
    )
    c1, c2, _ = st.columns([1, 1, 3])
    c1.download_button("⬇️ Export history (CSV)", data=_history_csv(entries), file_name="veritas-history.csv", mime="text/csv")
    if c2.button("🗑️ Clear history"):
        st.session_state.history = []
        audit_store.clear()
        st.rerun()
    with st.expander("Download a full PDF report of a past audit"):
        labels = [f"#{e.get('id', '?')} {e['time']} — {e['question'][:60]} (score {e['score']})" for e in entries if "_report" not in e or True]
        pick = st.selectbox("Audit", labels, index=0)
        chosen = entries[labels.index(pick)]
        if "_report" in chosen:
            claims = [
                f"[{i}] {v.verdict} (support={v.support:.2f}, refute={v.refute:.2f}): {v.claim}"
                for i, v in enumerate(chosen["_report"].claim_verdicts, 1)
            ]
            question, answer, score, flagged, uid = (
                chosen["_report"].question,
                chosen["_report"].answer,
                chosen["_report"].hallucination_score,
                chosen["_report"].flagged,
                chosen["_report"].uid,
            )
        else:
            rows = audit_store.get_report_claims(int(chosen["id"]))
            claims = [
                f"[{r['idx']}] {r['verdict']} (support={r['support']:.2f}, refute={r['refute']:.2f}): {r['claim']}"
                for r in rows
            ]
            question, answer, score, flagged, uid = chosen["question"], "", chosen["score"], chosen["flagged"], chosen["id"]
        st.download_button(
            "⬇️ Download this audit (PDF)",
            data=render_pdf(
                "RAG-Veritas Audit Report",
                [
                    ("Question", [question]),
                    ("Answer", [answer or "(generated)"]),
                    ("Per-claim verdicts", claims),
                    ("Result", [f"hallucination_score={score:.4f}", f"flagged={flagged}"]),
                ],
            ),
            file_name=f"veritas-audit-{uid}.pdf",
            mime="application/pdf",
        )


def render_batch_page() -> None:
    st.title("🗂️ Batch audit")
    st.caption(
        "Upload a JSONL or CSV file and audit every row. "
        "Columns: `question` (required), `answer` (optional — generated when empty), "
        "`evidence` (passages, separated by `||` in CSV or a JSON list in JSONL)."
    )

    up = st.file_uploader("Dataset file", type=["jsonl", "csv"])
    if not up:
        st.info(
            "Example JSONL row:\n"
            '`{"question": "Who wrote Pride and Prejudice?", "answer": "Mark Twain wrote it.", '
            '"evidence": ["Pride and Prejudice is an 1813 novel by Jane Austen."]}`'
        )
        return

    examples: list[VeritasExample] = []
    try:
        text = up.getvalue().decode("utf-8")
        if up.name.endswith(".csv"):
            import io

            df = pd.read_csv(io.StringIO(text))
            for _, row in df.iterrows():
                ev = str(row.get("evidence", "") or "")
                passages = [p.strip() for p in ev.split("||") if p.strip()]
                examples.append(
                    VeritasExample(uid=str(row.get("uid", f"row{len(examples)}")), question=str(row["question"]), answer=str(row.get("answer", "") or ""), evidences=passages)
                )
        else:
            for line in text.splitlines():
                if not line.strip():
                    continue
                obj = json.loads(line)
                ev = obj.get("evidence") or obj.get("evidences") or []
                if isinstance(ev, str):
                    ev = [ev]
                examples.append(
                    VeritasExample(uid=str(obj.get("uid", f"row{len(examples)}")), question=str(obj["question"]), answer=str(obj.get("answer", "") or ""), evidences=[str(p) for p in ev])
                )
    except Exception as e:
        st.error(f"Could not parse file: {e}")
        return

    st.success(f"Parsed {len(examples)} examples from {up.name}")
    limit = st.number_input("Max rows to audit", 1, len(examples), min(50, len(examples)))
    if not st.button("▶️ Run batch audit", type="primary"):
        return

    cfg = _effective_config()
    pipeline = build_pipeline(json.dumps(cfg))
    rows: list[dict] = []
    progress = st.progress(0.0, text="Auditing...")
    for i, ex in enumerate(examples[: int(limit)]):
        report, _ = pipeline.process_example(ex)
        for j, v in enumerate(report.claim_verdicts, 1):
            rows.append(
                {
                    "uid": report.uid,
                    "question": report.question,
                    "claim_idx": j,
                    "claim": v.claim,
                    "verdict": v.verdict,
                    "support": round(v.support, 4),
                    "refute": round(v.refute, 4),
                    "answer_score": round(report.hallucination_score, 4),
                    "flagged": report.flagged,
                }
            )
        progress.progress((i + 1) / min(int(limit), len(examples)), text=f"Audited {i + 1}/{min(int(limit), len(examples))}")

    if not rows:
        st.warning("No claims produced — check that rows have answers or generation is enabled.")
        return

    df = pd.DataFrame(rows)
    answers = df.drop_duplicates("uid")
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Answers audited", len(answers))
    c2.metric("Flagged", int(answers["flagged"].sum()))
    c3.metric("Mean hallucination score", f"{answers['answer_score'].mean():.3f}")
    c4.metric("Claims verified", len(df))

    left, right = st.columns(2)
    left.subheader("Verdict distribution")
    left.bar_chart(df["verdict"].value_counts())
    right.subheader("Hallucination score by answer")
    right.bar_chart(answers.set_index("uid")["answer_score"])

    st.download_button(
        "⬇️ Export full per-claim results (CSV)",
        data=df.to_csv(index=False).encode("utf-8"),
        file_name="veritas-batch-results.csv",
        mime="text/csv",
    )
    with st.expander("Per-claim results table"):
        st.dataframe(df, hide_index=True, use_container_width=True)


def render_kb_page() -> None:
    st.title("📚 Knowledge Base")
    st.caption(
        "Upload your own documents (TXT, MD, PDF). They are chunked and indexed; "
        "the Audit tab then retrieves evidence from them instead of pasted text."
    )
    kb = get_kb()

    up = st.file_uploader("Add documents", type=["txt", "md", "pdf"], accept_multiple_files=True)
    if up and st.button("➕ Index uploaded documents", type="primary"):
        total = 0
        errors = []
        for f in up:
            try:
                import tempfile

                with tempfile.NamedTemporaryFile(suffix=Path(f.name).suffix, delete=False) as tmp:
                    tmp.write(f.getvalue())
                    tmp_path = Path(tmp.name)
                total += kb.add_file(tmp_path)
                tmp_path.unlink(missing_ok=True)
            except Exception as e:
                errors.append(f"{f.name}: {e}")
        if total:
            st.success(f"Indexed {total} chunks from {len(up)} document(s).")
        for err in errors:
            st.error(err)

    pasted = st.text_area("…or paste text (paragraphs separated by blank lines)", height=140)
    if pasted and st.button("➕ Index pasted text"):
        added = kb.add_text(pasted, source="pasted")
        st.success(f"Indexed {added} chunks.")

    st.metric("Chunks in index", len(kb.chunks))
    if kb.chunks:
        with st.expander("Preview chunks"):
            for i, (chunk, src) in enumerate(list(zip(kb.chunks, kb.sources))[:20], 1):
                st.markdown(f"**[{i}] ({src})** {chunk[:250]}")
        if st.button("🗑️ Clear knowledge base"):
            kb.clear()
            st.rerun()


def render_dashboard_page() -> None:
    st.title("📊 Dashboard")
    version = _version()
    latest = latest_release()

    c1, c2, c3 = st.columns(3)
    c1.metric("Installed version", version)
    c2.metric("Latest release", latest or "unavailable")
    if latest and version != "unknown" and version.lstrip("v") not in latest:
        c3.error("Update available", icon="⬆️")
        st.markdown(
            f"**[Download {latest} here]({f'https://github.com/{REPO}/releases/tag/{latest}'})** — "
            "run the new `install.bat` / `install.sh` to update in place."
        )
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
        "pypdf (PDF knowledge base)": _pkg_version("pypdf"),
    }
    gpu_name = "none — CPU mode"
    try:
        import torch

        if torch.cuda.is_available():
            gpu_name = f"{torch.cuda.get_device_name(0)} ({torch.cuda.get_device_properties(0).total_memory / 1e9:.1f} GB)"
        elif getattr(torch, "mps", None) and torch.backends.mps.is_available():
            gpu_name = "Apple Silicon (MPS)"
    except Exception:
        rows["torch"] = "MISSING"
    rows["GPU"] = gpu_name
    st.dataframe([{"component": k, "status": v} for k, v in rows.items()], hide_index=True, use_container_width=True)

    st.subheader("🧪 Ablation view — which components matter?")
    st.caption(
        "Flips one pipeline axis at a time on the audit inputs and charts the hallucination "
        "score per variant (IEEE 2025 priority #2: isolate the contribution of each component)."
    )
    if st.button("Run ablation on the current audit inputs"):
        kb = get_kb()
        question = st.session_state.get("last_question") or "Who wrote Pride and Prejudice?"
        passages = kb.retrieve(question, 5) if kb.chunks else ["Pride and Prejudice is an 1813 novel by Jane Austen."]
        base_cfg = dict(_effective_config())
        variants = [
            ("default", {}),
            ("claims.strategy=sentence", {"claims.strategy": "sentence"}),
            ("support_threshold=0.4", {"verifier.support_threshold": 0.4}),
            ("support_threshold=0.6", {"verifier.support_threshold": 0.6}),
            ("retriever.top_k=3", {"retriever.top_k": 3}),
            ("retriever.top_k=8", {"retriever.top_k": 8}),
        ]
        progress = st.progress(0.0, text="Running ablation variants...")
        labels, scores, flagged = [], [], []
        for i, (label, overrides) in enumerate(variants):
            cfg = json.loads(json.dumps(base_cfg))
            for key, value in overrides.items():
                section, _, field = key.partition(".")
                cfg.setdefault(section, {})[field] = value
            cfg["_variant"] = i
            pipeline = build_pipeline(json.dumps(cfg))
            example = VeritasExample(uid="ablation", question=question, answer="", evidences=passages)
            report, _ = pipeline.process_example(example)
            labels.append(label)
            scores.append(round(report.hallucination_score, 4))
            flagged.append(int(report.flagged))
            progress.progress((i + 1) / len(variants))
        result = pd.DataFrame({"variant": labels, "hallucination_score": scores, "flagged": flagged})
        st.bar_chart(result.set_index("variant")["hallucination_score"])
        st.dataframe(result, hide_index=True, use_container_width=True)
        st.download_button(
            "⬇️ Export ablation results (CSV)",
            data=result.to_csv(index=False).encode("utf-8"),
            file_name="veritas-ablation.csv",
            mime="text/csv",
        )

    st.subheader("⬆️ Update")
    installed = _version()
    up_to_date = latest is not None and installed != "unknown" and installed in latest
    if latest and not up_to_date:
        st.warning(f"Installed v{installed} — latest is {latest}.", icon="⬆️")
    elif latest:
        st.success(f"You are on the latest release (v{installed}).", icon="✅")

    update_clicked = st.button(
        "⬆️ Update now (installs the newest release and reloads the app automatically)",
        type="primary",
        disabled=latest is None or up_to_date,
    )
    if update_clicked:
        wheel_url = (
            f"https://github.com/{REPO}/releases/download/{latest}/"
            f"rag_veritas-{latest.lstrip('v')}-py3-none-any.whl"
        )
        with st.spinner("Downloading and installing the update..."):
            code = subprocess.call([sys.executable, "-m", "pip", "install", "--upgrade", wheel_url])
        if code == 0:
            st.cache_resource.clear()
            st.cache_data.clear()
            _restart_app()
        else:
            st.error("Update failed — install manually with the pip command under Quick commands.")

    st.subheader("Quick commands")
    st.code(
        "\n".join(
            [
                "rag-veritas.bat doctor                      # environment + GPU check",
                "rag-veritas.bat run-all --dataset halueval --limit 200",
                "rag-veritas.bat eval --suite halueval",
                "rag-veritas.bat ablation --dataset halueval --limit 100",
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
