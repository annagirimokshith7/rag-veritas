"""NLI-based evidence verifier.

Each claim is checked against every retrieved/available evidence passage with
a pretrained MNLI model. Probabilities for (evidence -> claim) entailment,
contradiction and neutrality are aggregated across passages into per-claim
support and refutation scores.
"""

from __future__ import annotations


def _torch():
    import torch

    return torch


class NLIVerifier:
    def __init__(self, model_name: str = "MoritzLaurer/DeBERTa-v3-base-mnli-fever-anli", batch_size: int = 16, device: str | None = None):
        self.model_name = model_name
        self.batch_size = batch_size
        self._device = device
        self._model = None
        self._tokenizer = None

    @property
    def device(self) -> str:
        if self._device is None:
            self._device = "cuda" if _torch().cuda.is_available() else "cpu"
        return self._device

    def _ensure_loaded(self):
        if self._model is not None:
            return
        from transformers import AutoModelForSequenceClassification, AutoTokenizer

        self._tokenizer = AutoTokenizer.from_pretrained(self.model_name)
        self._model = AutoModelForSequenceClassification.from_pretrained(self.model_name).to(self.device)
        self._model.eval()

    @staticmethod
    def _label_map(model_config) -> tuple[int, int, int]:
        """Return (entailment, contradiction, neutral) label ids robustly."""
        id2label = getattr(model_config, "id2label", {})
        lowered = {k: v.lower() for k, v in id2label.items()}
        entail = next((int(k) for k, v in lowered.items() if "entail" in v), 2)
        contra = next((int(k) for k, v in lowered.items() if "contradic" in v or "refut" in v), 0)
        neutral = next((int(k) for k, v in lowered.items() if "neutral" in v), 1)
        return entail, contra, neutral

    def score_pair_batch(self, premises: list[str], hypotheses: list[str]) -> list[dict[str, float]]:
        """Score premise->hypothesis pairs. Returns dicts with probs per pair."""
        self._ensure_loaded()
        entail_id, contra_id, neutral_id = self._label_map(self._model.config)
        torch = _torch()
        results: list[dict[str, float]] = []
        for start in range(0, len(premises), self.batch_size):
            batch_p = premises[start:start + self.batch_size]
            batch_h = hypotheses[start:start + self.batch_size]
            inputs = self._tokenizer(
                batch_p,
                batch_h,
                truncation=True,
                max_length=512,
                padding=True,
                return_tensors="pt",
            ).to(self.device)
            with torch.no_grad():
                logits = self._model(**inputs).logits
            probs = torch.nn.functional.softmax(logits, dim=-1).cpu().tolist()
            for row in probs:
                results.append(
                    {
                        "support": row[entail_id],
                        "refute": row[contra_id],
                        "neutral": row[neutral_id],
                    }
                )
        return results

    def verify_claim(self, claim: str, evidences: list[str]) -> dict[str, float]:
        """Aggregate NLI scores for one claim over all evidence passages.

        Aggregation: support = 1 - prod(1 - entail_i) (noisy-OR), so any single
        strongly supporting passage yields high support; refutation uses max.
        """
        if not evidences:
            return {"support": 0.0, "refute": 0.0, "neutral": 1.0, "best_support_idx": -1, "best_refute_idx": -1}
        pairs = self.score_pair_batch(premises=evidences, hypotheses=[claim] * len(evidences))
        support = 1.0
        for p in pairs:
            support *= 1.0 - p["support"]
        return {
            "support": 1.0 - support,
            "refute": max(p["refute"] for p in pairs),
            "neutral": min(p["neutral"] for p in pairs),
            "best_support_idx": max(range(len(pairs)), key=lambda i: pairs[i]["support"]),
            "best_refute_idx": max(range(len(pairs)), key=lambda i: pairs[i]["refute"]),
        }

    def verify_claims(self, claims: list[str], evidences: list[str]) -> list[dict[str, float]]:
        if not claims:
            return []
        if not evidences:
            return [{"support": 0.0, "refute": 0.0, "neutral": 1.0} for _ in claims]
        pairs = self.score_pair_batch(
            premises=[e for _ in claims for e in evidences],
            hypotheses=[c for c in claims for _ in evidences],
        )
        k = len(evidences)
        aggregated: list[dict[str, float]] = []
        for i in range(len(claims)):
            chunk = pairs[i * k:(i + 1) * k]
            support = 1.0
            for p in chunk:
                support *= 1.0 - p["support"]
            aggregated.append(
                {
                    "support": 1.0 - support,
                    "refute": max(p["refute"] for p in chunk),
                    "neutral": min(p["neutral"] for p in chunk),
                }
            )
        return aggregated


def build_verifier(config: dict) -> NLIVerifier:
    config = config or {}
    return NLIVerifier(
        model_name=config.get("nli_model", "MoritzLaurer/DeBERTa-v3-base-mnli-fever-anli"),
        batch_size=int(config.get("batch_size", 16)),
    )
