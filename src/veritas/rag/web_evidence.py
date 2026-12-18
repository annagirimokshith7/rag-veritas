"""Keyless external evidence retrieval for fact-checking.

Pulls independent evidence from outside the user-provided passages:
  - Wikipedia: always available, no API key, structured and citable.
  - DuckDuckGo web search: optional, via the keyless `ddgs` package
    (`pip install rag-veritas[web]`).

This is what turns the system from "verify claims against the given
passages" (where false evidence is accepted) into a fact-checker: false
claims contradict independent sources and get exposed.
"""

from __future__ import annotations

import json
import urllib.request
from urllib.parse import urlencode

_HEADERS = {"User-Agent": "RAG-Veritas/1.8 (academic fact-checking project)"}

_QUESTION_WORDS = {
    "who", "what", "when", "where", "why", "which", "how", "is", "are", "was",
    "were", "did", "do", "does", "can", "could", "the", "a", "an", "of", "in",
    "on", "at", "to", "by", "for", "with", "about",
}


def _clean_query(query: str) -> str:
    """Drop interrogative/stop words so Wikipedia ranks the topic, not films."""
    tokens = [t for t in query.replace("?", " ").split() if t.lower() not in _QUESTION_WORDS]
    return " ".join(tokens) or query


def _get_json(url: str) -> dict:
    req = urllib.request.Request(url, headers=_HEADERS)
    with urllib.request.urlopen(req, timeout=20) as resp:
        return json.loads(resp.read().decode("utf-8"))


def wikipedia_evidence(query: str, k: int = 3, max_chars: int = 1500) -> list[str]:
    """Search Wikipedia and return intro extracts for the top hits."""
    try:
        search = _get_json(
            "https://en.wikipedia.org/w/api.php?"
            + urlencode(
                {
                    "action": "query",
                    "format": "json",
                    "list": "search",
                    "srsearch": _clean_query(query),
                    "srlimit": k + 2,
                }
            )
        )
    except Exception:
        return []
    titles = [hit["title"] for hit in search.get("query", {}).get("search", [])]
    if not titles:
        return []
    try:
        extracts = _get_json(
            "https://en.wikipedia.org/w/api.php?"
            + urlencode(
                {
                    "action": "query",
                    "format": "json",
                    "prop": "extracts",
                    "explaintext": 1,
                    "exintro": 1,
                    "redirects": 1,
                    "titles": "|".join(titles),
                }
            )
        )
    except Exception:
        return []
    out: list[str] = []
    for page in extracts.get("query", {}).get("pages", {}).values():
        text = (page.get("extract") or "").strip()
        if text:
            out.append(f"[Wikipedia: {page.get('title', 'untitled')}] {text[:max_chars]}")
    return out


def ddg_evidence(query: str, k: int = 3) -> list[str]:
    """DuckDuckGo web snippets via the optional keyless `ddgs` package."""
    try:
        from ddgs import DDGS
    except ImportError:
        return []
    try:
        with DDGS() as ddgs:
            hits = ddgs.text(query, max_results=k)
        return [f"[Web: {h.get('title', '')}] {h.get('body', '')}" for h in hits if h.get("body")]
    except Exception:
        return []


def gather_evidence(query: str, k: int = 3, use_web: bool = True) -> list[str]:
    """Independent evidence for a question from all keyless sources."""
    evidence = wikipedia_evidence(query, k)
    if use_web:
        evidence.extend(ddg_evidence(query, k))
    return evidence
