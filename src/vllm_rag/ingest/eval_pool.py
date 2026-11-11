"""Eval candidate pool: resolved issues/discussions created on or after a cutoff date.

These are the raw material for a hand-labelled eval set. Each row carries the question, the
accepted/maintainer answer, linked PRs and the detected version, plus empty `label` fields
to fill in by hand.

Leakage note: candidates are also present in issues.jsonl / discussions.jsonl. Retrieval
evals must exclude a candidate's own record (ids are listed here) or they measure lookup,
not answering.
"""

from __future__ import annotations

from datetime import datetime
from pathlib import Path
from typing import Any

from .schema import parse_dt, read_jsonl, write_jsonl

LABEL_TEMPLATE = {
    "status": "unlabeled",
    "gold_answer": None,
    "answerable_from_docs": None,
    "expected_versions": None,
    "notes": None,
}


def candidate_row(rec: dict[str, Any]) -> dict[str, Any]:
    md = rec["metadata"]
    answer = md.get("answer")
    return {
        "id": rec["id"],
        "source_type": rec["source_type"],
        "url": rec["url"],
        "title": rec["title"],
        "created_at": rec["created_at"],
        "closed_at": md.get("closed_at"),
        "labels": md.get("labels", []),
        "question": md.get("question", ""),
        "accepted_answer": (
            {k: answer[k] for k in ("author", "role", "created_at", "url", "body")} if answer else None
        ),
        "resolution": md.get("resolution"),
        "answer_confidence": md.get("answer_confidence"),
        "linked_prs": [
            {k: pr.get(k) for k in ("number", "url", "title", "merged_at", "fixed_in", "body_excerpt")}
            for pr in md.get("linked_prs", [])
        ],
        "detected_version": md.get("detected_version"),
        "version_detections": md.get("version_detections", []),
        "fixed_in": md.get("fixed_in", []),
        "label": dict(LABEL_TEMPLATE),
    }


def build_eval_candidates(out_dir: Path, cutoff: datetime) -> tuple[Path, dict[str, int]]:
    rows = []
    stats: dict[str, int] = {}
    for name in ("issues", "discussions"):
        recs = read_jsonl(out_dir / f"{name}.jsonl")
        picked = [candidate_row(r) for r in recs if parse_dt(r["created_at"]) >= cutoff]
        stats[name] = len(picked)
        rows.extend(picked)
    path = out_dir / "eval_candidates.jsonl"
    write_jsonl(path, rows)
    stats["total"] = len(rows)
    stats["with_detected_version"] = sum(1 for r in rows if r["detected_version"])
    return path, stats
