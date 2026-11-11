"""Regression tests on real GraphQL issue nodes recorded from vllm-project/vllm (2026-11-11)."""

from vllm_rag.ingest.issues import build_issue_record, linked_merged_prs

from .conftest import load_fixture


def test_58485_dev_build_version_resolved_via_git_sha(ctx):
    rec, outcome = build_issue_record(load_fixture("recorded/issue_58485.json"), ctx)
    det = rec.metadata["version_detections"][0]
    # collect_env: "0.30.1rc1.dev20+g9f07d023d.d20260923" -> commit is first released in 0.31.0
    assert (det["version"], det["source"], det["resolution"]) == (
        "0.31.0",
        "collect_env",
        "git-sha-contained",
    )
    assert outcome == "maintainer_answer"
    assert rec.metadata["answer_confidence"] == "medium"
    assert rec.metadata["linked_prs"] == []  # the only closing reference (#61005) is unmerged


def test_55709_closed_by_merged_pr_with_fixed_in(ctx):
    rec, outcome = build_issue_record(load_fixture("recorded/issue_55709.json"), ctx)
    assert outcome == "merged_pr"
    pr = rec.metadata["linked_prs"][0]
    assert (pr["number"], pr["via"], pr["fixed_in"]) == (55710, "closing_reference", "0.30.0")
    assert rec.metadata["fixed_in"] == ["0.30.0"]
    # version from the "vllm/vllm-openai-cpu:v0.28.0-arm64" docker image tag
    assert rec.versions[0] == "0.28.0" and rec.metadata["version_detections"][0]["source"] == "docker_tag"


def test_32588_unmerged_cross_linked_prs_rejected_and_noise_dropped(ctx):
    node = load_fixture("recorded/issue_32588.json")
    assert len(node["closedByPullRequestsReferences"]["nodes"]) == 8
    assert linked_merged_prs(node, ctx)[0] == []
    rec, _ = build_issue_record(node, ctx)
    assert rec.metadata["comments_dropped"] == {"bot": 1, "claim": 2}
    assert rec.metadata["comments_kept"] == 17
