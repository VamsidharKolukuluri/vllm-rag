"""Closed GitHub issues that were actually resolved.

Kept if (and only if), as of the snapshot date:
  - a maintainer answered (see roles.py), excluding the issue author answering themselves, or
  - a merged PR in vllm-project/vllm is linked as the resolution, via
      * `closedByPullRequestsReferences` (closing keywords / manual "Development" links), or
      * the `ClosedEvent.closer` (a merged PR, or a commit whose associated PR is merged).
    Plain timeline cross-references are NOT used: they include unmerged PRs and PRs merged
    in forks (observed on #31624, where the only "merged" cross-ref was a fork's PR #3).

`state_reason` and the bot `stale` label are recorded, not filtered on: ~7.3k closed issues
carry `stale`, and some of those still have a maintainer answer worth keeping.
"""

from __future__ import annotations

import logging
import re
from collections import Counter
from dataclasses import dataclass, field
from datetime import datetime
from typing import Any

from .github_client import GitHubClient
from .noise import NoiseOptions, clean_markdown, noise_reason
from .roles import RoleClassifier
from .schema import Record, parse_dt, sha256_text, to_iso
from .store import EntityStore, paginate_nested, sync_connection
from .versions import VersionDetector, version_key

log = logging.getLogger(__name__)

PR_FIELDS = "number url title body merged mergedAt mergeCommit { oid } repository { nameWithOwner }"
COMMENT_FIELDS = "id url body createdAt authorAssociation author { login __typename }"

ISSUES_QUERY = f"""
query($owner: String!, $name: String!, $first: Int!, $after: String, $since: DateTime) {{
  rateLimit {{ cost remaining resetAt }}
  repository(owner: $owner, name: $name) {{
    issues(states: CLOSED, first: $first, after: $after,
           orderBy: {{ field: UPDATED_AT, direction: DESC }}, filterBy: {{ since: $since }}) {{
      pageInfo {{ hasNextPage endCursor }}
      nodes {{
        id number title url body createdAt updatedAt closedAt stateReason
        authorAssociation author {{ login __typename }}
        labels(first: 30) {{ nodes {{ name }} }}
        comments(first: 100) {{
          totalCount pageInfo {{ hasNextPage endCursor }}
          nodes {{ {COMMENT_FIELDS} }}
        }}
        closedByPullRequestsReferences(first: 10, includeClosedPrs: true) {{
          nodes {{ {PR_FIELDS} }}
        }}
        timelineItems(itemTypes: [CLOSED_EVENT], last: 1) {{
          nodes {{
            ... on ClosedEvent {{
              createdAt
              closer {{
                __typename
                ... on PullRequest {{ {PR_FIELDS} }}
                ... on Commit {{
                  oid url
                  associatedPullRequests(first: 3) {{ nodes {{ {PR_FIELDS} }} }}
                }}
              }}
            }}
          }}
        }}
      }}
    }}
  }}
}}"""

PR_BODY_EXCERPT_CHARS = 1500
MIN_ANSWER_CHARS = 40
# Pings like "cc @someone" / "/cc @a @b": a maintainer routing the issue, not answering it.
_MENTION_ONLY = re.compile(r"^(?:/?cc\b|@[\w-]+|[\s,.:;!?/+-])*$", re.IGNORECASE)


def sync_issues(
    client: GitHubClient, store: EntityStore, owner: str, name: str, page_size: int, max_items: int | None
) -> dict[str, int]:
    def complete(node: dict[str, Any]) -> dict[str, Any]:
        if node["comments"]["pageInfo"]["hasNextPage"]:
            node["comments"] = paginate_nested(
                client, node["id"], "Issue", "comments", COMMENT_FIELDS, node["comments"]
            )
        return node

    return sync_connection(
        client,
        store,
        ISSUES_QUERY,
        {"owner": owner, "name": name, "since": store.watermark},
        ["repository", "issues"],
        page_size,
        max_items,
        complete,
    )


@dataclass
class BuildContext:
    repo: str
    snapshot: datetime
    roles: RoleClassifier
    detector: VersionDetector
    noise: NoiseOptions = field(default_factory=NoiseOptions)
    claim_max_chars: int = 400
    exclude_labels: set[str] = field(default_factory=set)
    # merge-commit sha -> (release version | None, how); None disables fixed_in
    commit_release: Any = None
    # PR number -> first release whose history carries it (catches patch-release cherry-picks)
    pr_release: Any = None


def _pr_entry(pr: dict[str, Any], via: str) -> dict[str, Any]:
    return {
        "number": pr["number"],
        "url": pr["url"],
        "title": pr["title"],
        "merged_at": pr.get("mergedAt"),
        "merge_commit": (pr.get("mergeCommit") or {}).get("oid"),
        "via": via,
        "body_excerpt": clean_markdown(pr.get("body") or "")[:PR_BODY_EXCERPT_CHARS],
    }


def _pr_release(ctx: BuildContext, pr: dict[str, Any]) -> str | None:
    return ctx.pr_release(pr["number"]) if ctx.pr_release else None


def linked_merged_prs(node: dict[str, Any], ctx: BuildContext) -> tuple[list[dict], dict | None]:
    """Merged same-repo PRs that resolved the issue, plus a closing commit if any."""
    cands: list[tuple[dict, str]] = [
        (pr, "closing_reference")
        for pr in (node.get("closedByPullRequestsReferences") or {}).get("nodes") or []
        if pr
    ]
    closing_commit = None
    for ev in (node.get("timelineItems") or {}).get("nodes") or []:
        closer = (ev or {}).get("closer") or {}
        if closer.get("__typename") == "PullRequest":
            cands.append((closer, "closed_by_pr"))
        elif closer.get("__typename") == "Commit":
            closing_commit = {"sha": closer["oid"], "url": closer["url"]}
            for pr in (closer.get("associatedPullRequests") or {}).get("nodes") or []:
                if pr:
                    cands.append((pr, "closed_by_commit"))
    by_number: dict[int, dict] = {}
    for pr, via in cands:
        same_repo = (pr.get("repository") or {}).get("nameWithOwner", "").lower() == ctx.repo.lower()
        merged_in_window = (
            pr.get("merged") and pr.get("mergedAt") and parse_dt(pr["mergedAt"]) <= ctx.snapshot
        )
        if same_repo and merged_in_window and pr["number"] not in by_number:
            by_number[pr["number"]] = _pr_entry(pr, via)
    prs = [by_number[n] for n in sorted(by_number)]
    if ctx.commit_release:
        for pr in prs:
            ver, how = ctx.commit_release(pr["merge_commit"]) if pr["merge_commit"] else (None, "unknown")
            found = [v for v in (ver if how == "contained" else None, _pr_release(ctx, pr)) if v]
            pr["fixed_in"] = min(found, key=version_key) if found else None
    return prs, closing_commit


def filter_comments(
    comments: list[dict[str, Any]], ctx: BuildContext
) -> tuple[list[dict[str, Any]], Counter]:
    kept: list[dict[str, Any]] = []
    dropped: Counter = Counter()
    for c in sorted(comments, key=lambda c: (c["createdAt"], c.get("id", ""))):
        if parse_dt(c["createdAt"]) > ctx.snapshot:
            dropped["after_snapshot"] += 1
            continue
        role = ctx.roles.role(c.get("author"), c.get("authorAssociation"))
        if role == "bot":
            dropped["bot"] += 1
            continue
        reason = noise_reason(c.get("body"), role, ctx.claim_max_chars)
        if reason:
            dropped[reason] += 1
            continue
        body = clean_markdown(c.get("body"), ctx.noise)
        if not body:
            dropped["empty_after_clean"] += 1
            continue
        kept.append(
            {
                "author": ((c.get("author") or {}).get("login")) or "ghost",
                "role": role,
                "created_at": to_iso(parse_dt(c["createdAt"])),
                "url": c.get("url"),
                "body": body,
            }
        )
    return kept, dropped


def pick_answer(
    comments: list[dict[str, Any]], issue_author: str | None, closed_at: datetime | None
) -> dict[str, Any] | None:
    """Last maintainer comment (not by the issue author) made before closing.

    Mention-only comments ("cc @x") are never answers. Prefers the last comment with
    >= MIN_ANSWER_CHARS of text, so a trailing "Closing." doesn't shadow the real reply.
    """
    cands = [
        c
        for c in comments
        if c["role"] == "maintainer"
        and c["author"] != issue_author
        and (closed_at is None or parse_dt(c["created_at"]) <= closed_at)
        and not _MENTION_ONLY.match(_strip_quoted(c["body"]))
    ]
    if not cands:
        return None
    substantive = [c for c in cands if len("".join(c["body"].split())) >= MIN_ANSWER_CHARS]
    return (substantive or cands)[-1]


def _strip_quoted(body: str) -> str:
    return "\n".join(ln for ln in body.splitlines() if not ln.lstrip().startswith(">")).strip()


def answer_confidence(resolution: str, state_reason: str | None) -> str:
    """How much to trust that the record contains a real resolution.

    high:   a merged PR in this repo resolved it
    medium: maintainer answer, and the issue was closed as COMPLETED
    low:    maintainer answer on an issue closed as not planned / stale / duplicate.
            Spot checks found these are often triage comments, not answers.
    """
    if resolution in ("merged_pr", "both"):
        return "high"
    return "medium" if state_reason == "COMPLETED" else "low"


def render_thread(question: str, comments: list[dict], answer: dict | None, prs: list[dict]) -> str:
    parts = [question or "_(no description)_"]
    if comments:
        parts.append("---\n\n### Thread")
        for c in comments:
            tag = " — **accepted answer**" if answer is not None and c is answer else ""
            parts.append(f"**@{c['author']}** ({c['role']}, {c['created_at'][:10]}){tag}:\n\n{c['body']}")
    if prs:
        parts.append("---\n\n### Resolution")
        for pr in prs:
            fixed = f", released in v{pr['fixed_in']}" if pr.get("fixed_in") else ""
            merged = (pr["merged_at"] or "")[:10]
            parts.append(f"- Fixed by #{pr['number']}: {pr['title']} (merged {merged}{fixed})")
    return "\n\n".join(parts).strip()


def build_issue_record(node: dict[str, Any], ctx: BuildContext) -> tuple[Record | None, str]:
    labels = sorted(lbl["name"] for lbl in (node.get("labels") or {}).get("nodes") or [])
    if ctx.exclude_labels & set(labels):
        return None, "excluded_label"
    created = parse_dt(node["createdAt"])
    closed = parse_dt(node["closedAt"]) if node.get("closedAt") else None
    if created > ctx.snapshot or closed is None or closed > ctx.snapshot:
        return None, "outside_snapshot"
    if ctx.roles.role(node.get("author"), node.get("authorAssociation")) == "bot":
        return None, "bot_author"

    author = (node.get("author") or {}).get("login")
    comments, dropped = filter_comments((node.get("comments") or {}).get("nodes") or [], ctx)
    answer = pick_answer(comments, author, closed)
    prs, closing_commit = linked_merged_prs(node, ctx)
    if answer is None and not prs:
        return None, "no_resolution"

    detections = ctx.detector.detect(node.get("title"), node.get("body"))
    question = clean_markdown(node.get("body"), ctx.noise)
    body = render_thread(question, comments, answer, prs)
    author_role = ctx.roles.role(node.get("author"), node.get("authorAssociation"))
    resolution = "both" if answer and prs else ("maintainer_answer" if answer else "merged_pr")
    record = Record(
        id=f"issue:{node['number']}",
        source_type="issue",
        url=node["url"],
        title=node["title"].strip(),
        body=body,
        versions=[d.version for d in detections],
        created_at=node["createdAt"],
        updated_at=node["updatedAt"],
        author_role=author_role,
        content_sha256=sha256_text(body),
        metadata={
            "number": node["number"],
            "author": author,
            "labels": labels,
            "state_reason": node.get("stateReason"),
            "was_stale": "stale" in labels,
            "closed_at": to_iso(closed),
            "resolution": resolution,
            "answer_confidence": answer_confidence(resolution, node.get("stateReason")),
            "question": question,
            "answer": answer,
            "linked_prs": prs,
            "closing_commit": closing_commit,
            "detected_version": detections[0].version if detections else None,
            "version_detections": [d.to_dict() for d in detections],
            "fixed_in": sorted({p["fixed_in"] for p in prs if p.get("fixed_in")}),
            "comments_total": (node.get("comments") or {}).get("totalCount", 0),
            "comments_kept": len(comments),
            "comments_dropped": dict(sorted(dropped.items())),
        },
    )
    return record, resolution


def build_issue_records(store: EntityStore, ctx: BuildContext) -> tuple[list[Record], dict[str, Any]]:
    records = []
    outcomes: Counter = Counter()
    dropped_comments: Counter = Counter()
    for node in store:
        rec, outcome = build_issue_record(node, ctx)
        outcomes[outcome] += 1
        if rec:
            records.append(rec)
            dropped_comments.update(rec.metadata["comments_dropped"])
    stats = {
        "answer_confidence": dict(sorted(Counter(r.metadata["answer_confidence"] for r in records).items())),
        "cached_nodes": sum(outcomes.values()),
        "kept": len(records),
        "outcomes": dict(sorted(outcomes.items())),
        "comments_dropped": dict(sorted(dropped_comments.items())),
        "with_detected_version": sum(1 for r in records if r.versions),
    }
    return records, stats
