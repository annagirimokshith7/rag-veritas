"""End-to-end Veritas pipeline with ablation switches.

Pipeline stages (each independently toggleable for the ablation study):
    1. retrieval      (bm25 | dense, top_k)
    2. generation     (optional; datasets with pre-generated answers skip it)
    3. claim decomposition (atomic | sentence)
    4. NLI verification against evidence
    5. verdict assignment + answer-level scoring
"""

from __future__ import annotations

from dataclasses import dataclass

from .data.halueval import VeritasExample
from .metrics.baselines import compute_baselines
from .rag.generator import RAGGenerator, build_generator
from .rag.retriever import BaseRetriever, build_retriever
from .verify.claims import decompose_claims
from .verify.nli import NLIVerifier, build_verifier
from .verify.verdicts import AnswerReport, aggregate_answer_score, assign_verdicts


@dataclass
class PipelineConfig:
    retriever_type: str = "bm25"
    dense_model: str = "sentence-transformers/all-MiniLM-L6-v2"
    top_k: int = 5
    generate_answers: bool = False
    generator_model: str = "Qwen/Qwen2.5-3B-Instruct"
    generator_backend: str = "local"
    generator_api_base: str | None = None
    generator_api_key: str | None = None
    generator_max_new_tokens: int = 256
    generator_temperature: float = 0.0
    load_in_4bit: bool = True
    claim_strategy: str = "atomic"
    nli_model: str = "MoritzLaurer/DeBERTa-v3-base-mnli-fever-anli"
    batch_size: int = 16
    support_threshold: float = 0.5
    refute_threshold: float = 0.5
    flag_threshold: float = 0.5
    baseline_metrics: tuple[str, ...] = ("lexical_overlap",)
    seed: int = 42

    @classmethod
    def from_dict(cls, config: dict) -> "PipelineConfig":
        config = config or {}
        ret = config.get("retriever", {}) or {}
        gen = config.get("generator", {}) or {}
        ver = config.get("verifier", {}) or {}
        claims = config.get("claims", {}) or {}
        metrics = config.get("metrics", {}) or {}
        return cls(
            retriever_type=ret.get("type", "bm25"),
            dense_model=ret.get("dense_model", cls.dense_model),
            top_k=int(ret.get("top_k", 5)),
            generate_answers=bool(gen.get("enabled", False)),
            generator_model=gen.get("model_name", cls.generator_model),
            generator_backend=gen.get("backend", "local"),
            generator_api_base=gen.get("api_base"),
            generator_api_key=gen.get("api_key"),
            generator_max_new_tokens=int(gen.get("max_new_tokens", 256)),
            generator_temperature=float(gen.get("temperature", 0.0)),
            load_in_4bit=bool(gen.get("load_in_4bit", True)),
            claim_strategy=claims.get("strategy", "atomic"),
            nli_model=ver.get("nli_model", cls.nli_model),
            batch_size=int(ver.get("batch_size", 16)),
            support_threshold=float(ver.get("support_threshold", 0.5)),
            refute_threshold=float(ver.get("refute_threshold", 0.5)),
            flag_threshold=float(ver.get("answer_flag_threshold", 0.5)),
            baseline_metrics=tuple(metrics.get("baselines", ("lexical_overlap",))),
            seed=int(config.get("seed", 42)),
        )


class VeritasPipeline:
    def __init__(self, config: PipelineConfig | dict | None = None):
        if isinstance(config, PipelineConfig):
            self.config = config
        else:
            self.config = PipelineConfig.from_dict(config or {})
        self.retriever: BaseRetriever = build_retriever(
            {"type": self.config.retriever_type, "dense_model": self.config.dense_model}
        )
        self.generator: RAGGenerator | None = build_generator(
            {
                "model_name": self.config.generator_model,
                "load_in_4bit": self.config.load_in_4bit,
                "backend": self.config.generator_backend,
                "api_base": self.config.generator_api_base,
                "api_key": self.config.generator_api_key,
                "max_new_tokens": self.config.generator_max_new_tokens,
                "temperature": self.config.generator_temperature,
            }
        ) if self.config.generate_answers else None
        self.verifier = NLIVerifier(model_name=self.config.nli_model, batch_size=self.config.batch_size)

    def process_example(self, example: VeritasExample) -> tuple[AnswerReport, dict[str, float]]:
        evidences = list(example.evidences)
        if self.generator is not None:
            top = self.retriever.retrieve(example.question, evidences, self.config.top_k) if evidences else []
            answer = self.generator.answer(example.question, top)
            evidences = top or evidences
        else:
            answer = example.answer

        claims = decompose_claims(answer, strategy=self.config.claim_strategy)
        scores = self.verifier.verify_claims(claims, evidences)
        verdicts = assign_verdicts(
            claims,
            scores,
            evidences,
            support_threshold=self.config.support_threshold,
            refute_threshold=self.config.refute_threshold,
        )
        score, flagged = aggregate_answer_score(verdicts, flag_threshold=self.config.flag_threshold)
        report = AnswerReport(
            uid=example.uid,
            question=example.question,
            answer=answer,
            hallucination_score=score,
            flagged=flagged,
            claim_verdicts=verdicts,
        )
        baselines = compute_baselines(answer, evidences, list(self.config.baseline_metrics))
        return report, baselines

    def run(self, examples: list[VeritasExample]) -> tuple[list[AnswerReport], list[dict[str, float]]]:
        reports: list[AnswerReport] = []
        baseline_rows: list[dict[str, float]] = []
        for example in examples:
            report, baselines = self.process_example(example)
            reports.append(report)
            baseline_rows.append(baselines)
        return reports, baseline_rows
