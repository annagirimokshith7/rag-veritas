"""Retrieval module: BM25 and dense retrievers behind one interface.

Ablation axis: retriever type and top_k. The pipeline can isolate the
retriever's contribution to downstream hallucination detection accuracy.
"""

from __future__ import annotations

from abc import ABC, abstractmethod

import numpy as np


class BaseRetriever(ABC):
    @abstractmethod
    def retrieve(self, query: str, corpus: list[str], top_k: int) -> list[str]:
        """Return the top_k most relevant passages from corpus for query."""


class BM25Retriever(BaseRetriever):
    """Lexical BM25 retrieval over an in-memory corpus."""

    def __init__(self) -> None:
        self._bm25 = None
        self._corpus: list[str] = []

    def _ensure_index(self, corpus: list[str]) -> None:
        if self._bm25 is not None and self._corpus == corpus:
            return
        from rank_bm25 import BM25Okapi

        self._corpus = list(corpus)
        tokenized = [self._tokenize(doc) for doc in self._corpus]
        self._bm25 = BM25Okapi(tokenized) if any(tokenized) else None

    @staticmethod
    def _tokenize(text: str) -> list[str]:
        return [t for t in text.lower().split() if t]

    def retrieve(self, query: str, corpus: list[str], top_k: int) -> list[str]:
        if not corpus:
            return []
        self._ensure_index(corpus)
        if self._bm25 is None:
            return corpus[:top_k]
        scores = self._bm25.get_scores(self._tokenize(query))
        order = np.argsort(scores)[::-1][:top_k]
        return [corpus[int(i)] for i in order]


class DenseRetriever(BaseRetriever):
    """Dense retrieval with sentence-transformers embeddings (GPU-friendly)."""

    def __init__(self, model_name: str = "sentence-transformers/all-MiniLM-L6-v2") -> None:
        self.model_name = model_name
        self._model = None

    def _ensure_model(self):
        if self._model is None:
            from sentence_transformers import SentenceTransformer

            self._model = SentenceTransformer(self.model_name)
        return self._model

    def retrieve(self, query: str, corpus: list[str], top_k: int) -> list[str]:
        if not corpus:
            return []
        model = self._ensure_model()
        doc_emb = model.encode(corpus, normalize_embeddings=True, show_progress_bar=False)
        query_emb = model.encode([query], normalize_embeddings=True, show_progress_bar=False)[0]
        scores = doc_emb @ query_emb
        order = np.argsort(scores)[::-1][:top_k]
        return [corpus[int(i)] for i in order]


def build_retriever(config: dict) -> BaseRetriever:
    kind = (config or {}).get("type", "bm25").lower()
    if kind == "bm25":
        return BM25Retriever()
    if kind == "dense":
        return DenseRetriever(model_name=config.get("dense_model", "sentence-transformers/all-MiniLM-L6-v2"))
    raise ValueError(f"Unknown retriever type: {kind!r}")
