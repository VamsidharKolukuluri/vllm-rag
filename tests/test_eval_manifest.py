import json
from datetime import UTC, datetime
from pathlib import Path

from vllm_rag.ingest.config import load_config
from vllm_rag.ingest.discussions import build_discussion_record
from vllm_rag.ingest.eval_pool import build_eval_candidates
from vllm_rag.ingest.issues import build_issue_record
from vllm_rag.ingest.manifest import update_manifest
from vllm_rag.ingest.schema import write_records

from .conftest import load_fixture

CONFIG = Path(__file__).parents[1] / "config" / "corpus.yaml"


def build_outputs(ctx, out: Path):
    issue, _ = build_issue_record(load_fixture("issue_resolved.json"), ctx)
    disc, _ = build_discussion_record(load_fixture("discussion_answered.json"), ctx)
    write_records(out / "issues.jsonl", [issue])
    write_records(out / "discussions.jsonl", [disc])


def test_eval_candidates_respect_cutoff(ctx, tmp_path):
    build_outputs(ctx, tmp_path)
    _, stats = build_eval_candidates(tmp_path, datetime(2025, 7, 15, tzinfo=UTC))
    rows = [json.loads(line) for line in (tmp_path / "eval_candidates.jsonl").read_text().splitlines()]
    assert [r["id"] for r in rows] == ["issue:70001"]  # discussion created 2025-07-10 < cutoff
    row = rows[0]
    assert row["detected_version"] == "0.10.1"
    assert row["accepted_answer"]["author"] == "maintainer-a"
    assert row["linked_prs"][0]["number"] == 70100 and row["linked_prs"][0]["fixed_in"] == "0.10.2"
    assert "collect_env" in row["question"]
    assert row["label"]["status"] == "unlabeled"
    assert row["answer_confidence"] == "high" and row["resolution"] == "both"
    assert stats == {"issues": 1, "discussions": 0, "total": 1, "with_detected_version": 1}


def test_outputs_and_manifest_are_deterministic(ctx, tmp_path):
    cfg = load_config(CONFIG)
    hashes = []
    for run in ("a", "b"):
        out = tmp_path / run
        build_outputs(ctx, out)
        build_eval_candidates(out, cfg.eval.cutoff_date)
        update_manifest(out, cfg, "issues", {"kept": 1})
        hashes.append((out / "manifest.json").read_text())
    assert hashes[0] == hashes[1]
    manifest = json.loads(hashes[0])
    assert set(manifest["files"]) == {"issues", "discussions", "eval_candidates"}
    assert manifest["files"]["issues"]["records"] == 1
    assert manifest["snapshot_date"] == "2026-11-10T00:00:00Z"
    assert len(manifest["config_sha256"]) == 64


def test_config_pins_tags():
    cfg = load_config(CONFIG)
    assert cfg.docs.tags == ["v0.27.1", "v0.28.0", "v0.29.0", "v0.30.0", "v0.31.0", "v0.32.0"]
