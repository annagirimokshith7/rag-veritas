"""Tests for the persistent audit store and claim attribution."""

from pathlib import Path

from veritas.data.halueval import VeritasExample
from veritas.explain.attribution import attribute, best_sentence
from veritas.pipeline import PipelineConfig, VeritasPipeline
from veritas.rag.knowledge_base import KnowledgeBase
from veritas.store import clear, get_report_claims, list_audits, save_report


def _report(tmp_path: Path):
    pipeline = VeritasPipeline(PipelineConfig.from_dict({"generator": {"enabled": False}}))
    example = VeritasExample(
        uid="t1",
        question="Who wrote Pride and Prejudice?",
        answer="Jane Austen wrote Pride and Prejudice in 1813. It was written by Mark Twain.",
        evidences=["Pride and Prejudice is an 1813 novel by Jane Austen. It was published in 1813."],
    )
    report, _ = pipeline.process_example(example)
    return report


def test_store_roundtrip(tmp_path: Path):
    db = tmp_path / "history.db"
    report = _report(tmp_path)
    audit_id = save_report(report, db)
    audits = list_audits(db_path=db)
    assert len(audits) == 1
    assert audits[0]["id"] == audit_id
    assert audits[0]["flagged"] is True or audits[0]["flagged"] == 1
    claims = get_report_claims(audit_id, db)
    assert len(claims) == len(report.claim_verdicts)
    assert [c["idx"] for c in claims] == list(range(1, len(claims) + 1))
    clear(db)
    assert list_audits(db_path=db) == []


def test_best_sentence_picks_relevant_sentence():
    passage = "Pride and Prejudice is an 1813 novel by Jane Austen. It is set in rural England."
    assert best_sentence("Austen wrote the novel in 1813", passage).startswith("Pride and Prejudice")


def test_attribute_resolves_kb_source():
    kb = KnowledgeBase()
    kb.add_text(
        "Pride and Prejudice is an 1813 novel by Jane Austen. It is set in rural England.",
        source="my-doc.pdf",
    )
    sentence, source = attribute(
        "Austen wrote the novel in 1813",
        "Pride and Prejudice is an 1813 novel by Jane Austen. It is set in rural England.",
        kb,
    )
    assert source == "my-doc.pdf"
    assert sentence
