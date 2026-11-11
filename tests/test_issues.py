from datetime import UTC, datetime

from vllm_rag.ingest.discussions import build_discussion_record
from vllm_rag.ingest.issues import build_issue_record, linked_merged_prs, pick_answer

from .conftest import load_fixture


def test_resolved_issue_record(ctx):
    rec, outcome = build_issue_record(load_fixture("issue_resolved.json"), ctx)
    assert outcome == "both"
    md = rec.metadata
    assert rec.id == "issue:70001" and rec.source_type == "issue" and rec.author_role == "user"
    # version: collect_env dev build resolved through the git sha, then the pip pin
    assert rec.versions == ["0.10.1", "0.10.0"]
    assert md["detected_version"] == "0.10.1"
    assert md["version_detections"][0]["resolution"] == "git-sha-contained"
    # answer: last *substantive* maintainer comment before close, not the trailing "Closing."
    assert md["answer"]["author"] == "maintainer-a" and "contiguous" in md["answer"]["body"]
    assert md["labels"] == ["bug", "quantization"] and md["was_stale"] is False


def test_linked_prs_exclude_unmerged_and_fork_prs(ctx):
    prs, commit = linked_merged_prs(load_fixture("issue_resolved.json"), ctx)
    assert [p["number"] for p in prs] == [70100]
    assert prs[0]["via"] == "closing_reference"
    assert prs[0]["fixed_in"] == "0.10.2"
    assert "markdownlint" not in prs[0]["body_excerpt"]  # PR body is noise-cleaned
    assert commit == {
        "sha": "1111111aaaaaaa",
        "url": "https://github.com/vllm-project/vllm/commit/1111111aaaaaaa",
    }


def test_fixed_in_takes_the_earliest_of_merge_commit_and_cherry_pick(ctx):
    node = load_fixture("issue_resolved.json")
    ctx.pr_release = {70100: "0.10.1"}.get  # cherry-picked into a patch release
    assert linked_merged_prs(node, ctx)[0][0]["fixed_in"] == "0.10.1"
    ctx.pr_release = {70100: "0.11.0"}.get  # a later release can't override the merge commit
    assert linked_merged_prs(node, ctx)[0][0]["fixed_in"] == "0.10.2"


def test_pr_merged_after_snapshot_is_not_a_resolution(ctx):
    ctx.snapshot = datetime(2025, 9, 1, tzinfo=UTC)
    node = load_fixture("issue_resolved.json")
    assert linked_merged_prs(node, ctx)[0] == []
    rec, outcome = build_issue_record(node, ctx)
    assert rec is None and outcome == "outside_snapshot"  # closed after the snapshot, too


def test_comment_noise_filtering_and_snapshot(ctx):
    rec, _ = build_issue_record(load_fixture("issue_resolved.json"), ctx)
    dropped = rec.metadata["comments_dropped"]
    assert dropped == {"after_snapshot": 1, "bot": 1, "claim": 1, "ping": 2}
    assert rec.metadata["comments_kept"] == 3
    body = rec.body
    for gone in ("can I be assigned", "automatically marked as stale", "Any update?", "after the snapshot"):
        assert gone not in body
    assert "**@maintainer-a** (maintainer, 2025-09-01) — **accepted answer**" in body
    assert "- Fixed by #70100" in body and "released in v0.10.2" in body
    # question cleaned: env summary in, pip dump/checklist out, traceback truncated
    q = rec.metadata["question"]
    assert "_Environment (collect_env): vLLM 0.10.1.dev412+gabc1234def" in q
    assert "Before submitting" not in q and "[core.py:700]" not in q
    assert "[... 2 frames truncated ...]" in q
    assert "RuntimeError: Expected all tensors to be contiguous" in q


def test_unresolved_stale_issue_dropped(ctx):
    # Contributor suggestion + bot close, no maintainer and no PR -> not resolved.
    rec, outcome = build_issue_record(load_fixture("issue_unresolved.json"), ctx)
    assert rec is None and outcome == "no_resolution"


def test_codeowner_answer_counts_as_maintainer(ctx):
    node = load_fixture("issue_unresolved.json")
    node["comments"]["nodes"][1]["author"]["login"] = "codeowner-x"
    rec, outcome = build_issue_record(node, ctx)
    assert outcome == "maintainer_answer"
    assert rec.metadata["was_stale"] is True and rec.metadata["state_reason"] == "NOT_PLANNED"
    assert rec.versions == ["0.10.0"]


def test_excluded_label(ctx):
    node = load_fixture("issue_resolved.json")
    node["labels"]["nodes"].append({"name": "closed-as-slop"})
    assert build_issue_record(node, ctx) == (None, "excluded_label")


def test_pick_answer_ignores_self_answers_and_post_close():
    closed = datetime(2025, 1, 2, tzinfo=UTC)
    comments = [
        {"author": "op", "role": "maintainer", "created_at": "2025-01-01T00:00:00Z", "body": "x" * 50},
        {"author": "m", "role": "maintainer", "created_at": "2025-01-03T00:00:00Z", "body": "y" * 50},
    ]
    assert pick_answer(comments, "op", closed) is None


def test_discussion_record(ctx):
    rec, outcome = build_discussion_record(load_fixture("discussion_answered.json"), ctx)
    assert outcome == "accepted_answer"
    md = rec.metadata
    assert md["answer"]["author"] == "maintainer-c" and md["answer"]["role"] == "maintainer"
    assert md["category"] == "Q&A"
    assert rec.versions == ["0.9.2"] and md["version_detections"][0]["source"] == "docker_tag"
    assert md["comments_dropped"] == {"ping": 2}  # "following" + "Thanks!" reply
    assert "— **accepted answer**" in rec.body


def test_discussion_late_accepted_answer_falls_back_to_maintainer_rule(ctx):
    node = load_fixture("discussion_answered.json")
    ctx.snapshot = datetime(2025, 7, 10, 12, tzinfo=UTC)
    # answer chosen after the snapshot and the maintainer reply is after it too
    assert build_discussion_record(node, ctx) == (None, "no_resolution")


def test_discussion_maintainer_reply_without_accepted_answer(ctx):
    # vLLM's real situation: no category allows accepted answers.
    node = load_fixture("discussion_answered.json")
    node["answer"] = None
    node["answerChosenAt"] = None
    rec, outcome = build_discussion_record(node, ctx)
    assert outcome == "maintainer_reply"
    assert rec.metadata["answer"]["author"] == "maintainer-c"
    assert rec.metadata["answer_confidence"] == "low"  # still open
    node |= {"closed": True, "closedAt": "2025-07-12T00:00:00Z", "stateReason": "RESOLVED"}
    rec, _ = build_discussion_record(node, ctx)
    assert rec.metadata["answer_confidence"] == "medium"
    assert rec.metadata["state_reason"] == "RESOLVED"


def test_discussion_only_asker_replies_is_unresolved(ctx):
    node = load_fixture("discussion_answered.json")
    node["answer"] = None
    for c in node["comments"]["nodes"]:
        c["authorAssociation"] = "NONE"
    assert build_discussion_record(node, ctx) == (None, "no_resolution")


def test_mention_only_maintainer_comment_is_not_an_answer():
    closed = datetime(2025, 1, 9, tzinfo=UTC)
    base = {"author": "m", "role": "maintainer", "created_at": "2025-01-01T00:00:00Z"}
    for ping in ("cc @pavanimajety", "/cc @a @b", "@someone", "> long quoted question\n\ncc @x"):
        assert pick_answer([{**base, "body": ping}], "op", closed) is None, ping
    assert pick_answer([{**base, "body": "Please use MRV2"}], "op", closed)["body"] == "Please use MRV2"


def test_answer_confidence(ctx):
    rec, _ = build_issue_record(load_fixture("issue_resolved.json"), ctx)
    assert rec.metadata["answer_confidence"] == "high"  # merged PR
    node = load_fixture("issue_unresolved.json")
    node["comments"]["nodes"][1]["author"]["login"] = "codeowner-x"
    rec, _ = build_issue_record(node, ctx)
    assert rec.metadata["answer_confidence"] == "low"  # NOT_PLANNED + stale
    node["stateReason"] = "COMPLETED"
    rec, _ = build_issue_record(node, ctx)
    assert rec.metadata["answer_confidence"] == "medium"
