"""Persistent audit history in a local SQLite database.

Backs the web app's Audit History so it survives app restarts. The database
lives in ~/.rag-veritas/history.db (one row per audited answer, one row per
claim verdict).
"""

from __future__ import annotations

import json
import sqlite3
import time
from pathlib import Path

DB_PATH = Path.home() / ".rag-veritas" / "history.db"


def _connect(db_path: Path | None = None) -> sqlite3.Connection:
    path = db_path or DB_PATH
    path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(path)
    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS audits (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            ts TEXT NOT NULL,
            uid TEXT,
            question TEXT,
            answer TEXT,
            hallucination_score REAL,
            flagged INTEGER
        )
        """
    )
    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS claims (
            audit_id INTEGER NOT NULL REFERENCES audits(id),
            idx INTEGER,
            claim TEXT,
            verdict TEXT,
            support REAL,
            refute REAL,
            evidence TEXT
        )
        """
    )
    return conn


def save_report(report, db_path: Path | None = None) -> int:
    conn = _connect(db_path)
    try:
        cur = conn.execute(
            "INSERT INTO audits (ts, uid, question, answer, hallucination_score, flagged) VALUES (?, ?, ?, ?, ?, ?)",
            (
                time.strftime("%Y-%m-%d %H:%M:%S"),
                report.uid,
                report.question,
                report.answer,
                float(report.hallucination_score),
                int(report.flagged),
            ),
        )
        audit_id = cur.lastrowid
        for i, v in enumerate(report.claim_verdicts, 1):
            conn.execute(
                "INSERT INTO claims (audit_id, idx, claim, verdict, support, refute, evidence) VALUES (?, ?, ?, ?, ?, ?, ?)",
                (audit_id, i, v.claim, v.verdict, float(v.support), float(v.refute), v.best_evidence_text or ""),
            )
        conn.commit()
        return audit_id
    finally:
        conn.close()


def list_audits(limit: int = 200, db_path: Path | None = None) -> list[dict]:
    if isinstance(limit, Path):
        limit, db_path = 200, limit
    conn = _connect(db_path)
    conn.row_factory = sqlite3.Row
    try:
        rows = conn.execute(
            "SELECT id, ts, uid, question, answer, hallucination_score, flagged FROM audits ORDER BY id DESC LIMIT ?",
            (limit,),
        ).fetchall()
        counts = {
            r["audit_id"]: r
            for r in conn.execute(
                """SELECT audit_id,
                          COUNT(*) AS claims,
                          SUM(verdict = 'supported') AS supported,
                          SUM(verdict = 'refuted') AS refuted,
                          SUM(verdict = 'unverifiable') AS unverifiable
                   FROM claims GROUP BY audit_id"""
            )
        }
    finally:
        conn.close()
    out = []
    for r in rows:
        c = counts.get(r["id"])
        out.append(
            {
                "id": r["id"],
                "time": r["ts"],
                "question": r["question"],
                "score": round(r["hallucination_score"], 4),
                "flagged": bool(r["flagged"]),
                "claims": c["claims"] if c else 0,
                "supported": c["supported"] if c else 0,
                "refuted": c["refuted"] if c else 0,
                "unverifiable": c["unverifiable"] if c else 0,
            }
        )
    return out


def get_report_claims(audit_id: int, db_path: Path | None = None) -> list[dict]:
    conn = _connect(db_path)
    conn.row_factory = sqlite3.Row
    try:
        rows = conn.execute(
            "SELECT idx, claim, verdict, support, refute, evidence FROM claims WHERE audit_id = ? ORDER BY idx",
            (audit_id,),
        ).fetchall()
    finally:
        conn.close()
    return [dict(r) for r in rows]


def clear(db_path: Path | None = None) -> None:
    conn = _connect(db_path)
    try:
        conn.execute("DELETE FROM claims")
        conn.execute("DELETE FROM audits")
        conn.commit()
    finally:
        conn.close()
