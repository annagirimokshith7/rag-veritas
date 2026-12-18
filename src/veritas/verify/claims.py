"""Atomic claim decomposition.

Ablation axis: `atomic` (clause-level split with discourse-marker pruning)
vs `sentence` (plain sentence split). Isolating this component answers the
main paper's call for evaluation frameworks that measure the contribution of
individual mitigation components.
"""

from __future__ import annotations

import re

_SENTENCE_SPLIT = re.compile(r"(?<=[.!?])\s+")
_CLAUSE_SPLIT = re.compile(r",\s+(?=and |but |which |while |although |whereas )|\b(?:and|but)\s+(?=(?:it|this|that|he|she|they|we)\b)", re.IGNORECASE)
_DISCOURSE_PRUNES = ("however,", "moreover,", "in addition,", "furthermore,", "therefore,")


def split_sentences(text: str) -> list[str]:
    sentences = [s.strip() for s in _SENTENCE_SPLIT.split(text) if s.strip()]
    return sentences or ([text.strip()] if text.strip() else [])


def decompose_claims(text: str, strategy: str = "atomic") -> list[str]:
    """Decompose an answer into atomic claims.

    strategy="sentence": one claim per sentence.
    strategy="atomic":   sentences further split at clause boundaries and
                         discourse markers pruned for self-contained claims.
    """
    if not text or not text.strip():
        return []
    claims: list[str] = []
    for sentence in split_sentences(text):
        if strategy == "sentence":
            claims.append(sentence)
            continue
        parts = [p.strip(" ,;") for p in _CLAUSE_SPLIT.split(sentence) if p and p.strip(" ,;")]
        if len(parts) <= 1:
            parts = [sentence]
        for part in parts:
            low = part.lower()
            for marker in _DISCOURSE_PRUNES:
                if low.startswith(marker):
                    part = part[len(marker):].strip()
                    low = part.lower()
                    break
            if part:
                claims.append(part)
    # Deduplicate while preserving order.
    seen: set[str] = set()
    unique = [c for c in claims if not (c.lower() in seen or seen.add(c.lower()))]
    return unique
