"""Personal knowledge base: ingest documents, chunk them, BM25 retrieval.

Backs the web app's Knowledge Base tab: upload TXT/MD/PDF, and the Audit tab
retrieves evidence from your own documents instead of pasted passages.
PDF support requires the optional `pypdf` package (`pip install rag-veritas[kb]`).
"""

from __future__ import annotations

from pathlib import Path

import numpy as np


class KnowledgeBase:
    def __init__(self, chunk_words: int = 120):
        self.chunk_words = chunk_words
        self.chunks: list[str] = []
        self.sources: list[str] = []
        self._bm25 = None

    def add_text(self, text: str, source: str = "pasted") -> int:
        added = 0
        for para in text.split("\n\n"):
            words = para.split()
            for i in range(0, len(words), self.chunk_words):
                chunk = " ".join(words[i : i + self.chunk_words]).strip()
                if chunk:
                    self.chunks.append(chunk)
                    self.sources.append(source)
                    added += 1
        self._bm25 = None
        return added

    def add_file(self, path: Path) -> int:
        suffix = path.suffix.lower()
        if suffix == ".pdf":
            try:
                from pypdf import PdfReader
            except ImportError as e:
                raise RuntimeError("PDF support needs pypdf: pip install 'rag-veritas[kb]'") from e
            text = "\n\n".join(page.extract_text() or "" for page in PdfReader(str(path)).pages)
        else:
            text = path.read_text(encoding="utf-8", errors="ignore")
        return self.add_text(text, source=path.name)

    def retrieve_with_sources(self, query: str, top_k: int = 5) -> list[tuple[str, str]]:
        """Return (passage, source_document) pairs for the top_k chunks."""
        if not self.chunks:
            return []
        passages = self.retrieve(query, top_k)
        lookup = dict(zip(self.chunks, self.sources))
        return [(p, lookup.get(p, "unknown")) for p in passages]

    def retrieve(self, query: str, top_k: int = 5) -> list[str]:
        if not self.chunks:
            return []
        if self._bm25 is None:
            from rank_bm25 import BM25Okapi

            tokenized = [[t for t in c.lower().split() if t] for c in self.chunks]
            self._bm25 = BM25Okapi(tokenized) if any(tokenized) else None
        if self._bm25 is None:
            return self.chunks[:top_k]
        scores = self._bm25.get_scores([t for t in query.lower().split() if t])
        order = np.argsort(scores)[::-1][:top_k]
        return [self.chunks[int(i)] for i in order if scores[int(i)] > 0] or self.chunks[:top_k]

    def clear(self) -> None:
        self.chunks.clear()
        self.sources.clear()
        self._bm25 = None
