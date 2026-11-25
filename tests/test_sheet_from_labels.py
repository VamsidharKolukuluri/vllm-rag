"""Rebuilding the label sheet for exactly the labelled ids (no re-sampling), so committed labels
apply in a fresh clone."""

from __future__ import annotations

import json
import random
from pathlib import Path

import pytest
from typer.testing import CliRunner

from vllm_rag.cli import app
from vllm_rag.evals.datasets import build_label_sheet, label_sheet_for_ids, write_label_sheet
from vllm_rag.evals.labels import read_sheet

REPO = Path(__file__).resolve().parents[1]


def cand(n: int, title: str = "[Bug]: x") -> dict:
    return {
        "id": f"issue:{n}",
        "url": f"https://github.com/vllm-project/vllm/issues/{n}",
        "title": title,
        "question": f"question {n}",
        "accepted_answer": {"body": f"answer {n}", "role": "maintainer"},
        "answer_confidence": "high",
        "linked_prs": [{"number": n + 1, "title": "fix"}],
        "detected_version": "0.9.0" if n % 2 else None,
        "fixed_in": ["0.10.0"] if n % 3 == 0 else [],
    }


CANDS = [cand(n, "[Usage]: y" if n % 4 == 0 else "[Bug]: x") for n in range(100, 160)]


def test_rows_for_ids_match_the_sampled_rows():
    sampled = build_label_sheet(CANDS, 12, random.Random(13))
    ids = [r["id"] for r in sampled]
    assert label_sheet_for_ids(CANDS, list(reversed(ids))) == sampled  # same rows, sorted by id


def test_rows_keep_the_stratum_they_were_sampled_in():
    # issue:101 now has a detected version, so recomputing would put it in a "ver" stratum
    assert label_sheet_for_ids(CANDS, ["issue:101"])[0]["stratum"] == "bug|high|ver"
    rows = label_sheet_for_ids(CANDS, ["issue:101", "issue:102"], {"issue:101": "bug|high|nover"})
    assert [r["stratum"] for r in rows] == ["bug|high|nover", "bug|high|nover"]  # as sampled; recomputed
    assert rows[0]["detected_version"] == "0.9.0"  # the rest is the candidate's current data


def test_rows_for_ids_refuses_unknown_ids():
    with pytest.raises(ValueError, match="not eval candidates"):
        label_sheet_for_ids(CANDS, ["issue:100", "issue:999"])


@pytest.fixture
def env(tmp_path, monkeypatch):
    corpus = tmp_path / "corpus"
    corpus.mkdir()
    (corpus / "eval_candidates.jsonl").write_text("".join(json.dumps(c) + "\n" for c in CANDS))
    cfg = tmp_path / "rag.yaml"
    cfg.write_text(f"base: {REPO / 'config/rag.yaml'}\ncorpus_dir: {corpus}\neval_dir: {tmp_path / 'eval'}\n")
    labels = tmp_path / "labels.csv"
    labels.write_text(
        "id,answerable_y_n,gold_answer,gold_sources,applies_to_versions,notes,labelled_by\n"
        "issue:105,n,,,,,claude\nissue:142,y,Upgrade.,release:v0.10.0,,,claude\n"
    )
    return cfg, labels, tmp_path / "eval" / "label_sheet.csv"


def run(*args):
    return CliRunner().invoke(app, ["eval", *map(str, args)])


def test_cli_writes_then_keeps_the_sheet(env):
    cfg, labels, sheet = env
    # a re-sampled, unlabelled sheet (what build-sets writes) is replaced
    write_label_sheet(build_label_sheet(CANDS, 5, random.Random(1)), sheet)
    r = run("sheet-from-labels", labels, "--config", cfg)
    assert r.exit_code == 0, r.output
    assert [row["id"] for row in read_sheet(sheet)] == ["issue:105", "issue:142"]
    r = run("apply-labels", labels, "--config", cfg)
    assert r.exit_code == 0, r.output
    # once labelled, the same ids are kept as they are
    r = run("sheet-from-labels", labels, "--config", cfg)
    assert r.exit_code == 0 and "kept" in r.output
    assert read_sheet(sheet)[1]["gold_answer"] == "Upgrade."


def test_cli_never_overwrites_other_labels(env):
    cfg, labels, sheet = env
    rows = label_sheet_for_ids(CANDS, ["issue:110"])
    rows[0]["answerable_y_n"] = "n"
    write_label_sheet(rows, sheet)
    r = run("sheet-from-labels", labels, "--config", cfg)
    assert r.exit_code == 1
    assert [row["id"] for row in read_sheet(sheet)] == ["issue:110"]
