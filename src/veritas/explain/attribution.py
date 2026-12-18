"""Claim-level attribution: locate the exact evidence sentence behind a claim.

Given a claim and the evidence passage that verified it, find the single
sentence of that passage with the highest lexical overlap — the sentence a
reviewer can quote as the source. Also resolves which indexed document
(chunk) a passage came from when a Knowledge Base was used.
"""

from __future__ import annotations

import re

_SENTENCE_SPLIT = re.compile(r"(?<=[.!?])\s+")


def split_sentences(text: str) -> list[str]:
    return [s.strip() for s in _SENTENCE_SPLIT.split(text) if s.strip()]


def _tokens(text: str) -> set[str]:
    return {t for t in re.findall(r"[a-z0-9]+", text.lower()) if len(t) > 2}


def best_sentence(claim: str, passage: str) -> str:
    sentences = split_sentences(passage)
    if not sentences:
        return passage[:200]
    claim_tokens = _tokens(claim)
    best, best_score = sentences[0], -1.0
    for sentence in sentences:
        tokens = _tokens(sentence)
        if not tokens:
            continue
        score = len(claim_tokens & tokens) / max(1, len(claim_tokens))
        if score > best_score:
            best, best_score = sentence, score
    return best


def attribute(claim: str, passage: str, kb=None) -> tuple[str, str | None]:
    """Return (best evidence sentence, source document name or None)."""
    sentence = best_sentence(claim, passage)
    source = None
    if kb is not None and getattr(kb, "chunks", None):
        for chunk, src in zip(kb.chunks, kb.sources):
            if passage in chunk or chunk in passage:
                source = src
                break
    return sentence, source
