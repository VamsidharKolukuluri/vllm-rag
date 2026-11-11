"""GitHub Discussions that were answered (GraphQL only; there is no REST API).

The spec'd signal was an accepted answer, but vLLM has accepted answers switched off in
every discussion category (`isAnswerable: false`, including Q&A), so none of its ~490
discussions can have one. Discussions therefore use two rules, in order:

  1. accepted answer (kept for repos that do enable it)      -> answer_confidence high
  2. a maintainer reply from someone other than the asker,
     using the same maintainer definition and answer choice as issues
                                                             -> medium if the discussion was
                                                                closed as RESOLVED, else low

Comments and their replies are flattened chronologically and noise-filtered like issues.
"""

from __future__ import annotations

from collections import Counter
from typing import Any

from .github_client import GitHubClient
from .issues import BuildContext, filter_comments, pick_answer, render_thread
from .noise import clean_markdown
from .schema import Record, parse_dt, sha256_text, to_iso
from .store import EntityStore, paginate_nested, sync_connection

AUTHOR_FIELDS = "authorAssociation author { login __typename }"
COMMENT_FIELDS = (
    f"id url body createdAt isAnswer {AUTHOR_FIELDS} "
    f"replies(first: 30) {{ nodes {{ id url body createdAt {AUTHOR_FIELDS} }} }}"
)

DISCUSSIONS_QUERY = f"""
query($owner: String!, $name: String!, $first: Int!, $after: String) {{
  rateLimit {{ cost remaining resetAt }}
  repository(owner: $owner, name: $name) {{
    discussions(first: $first, after: $after, orderBy: {{ field: UPDATED_AT, direction: DESC }}) {{
      pageInfo {{ hasNextPage endCursor }}
      nodes {{
        id number title url body createdAt updatedAt answerChosenAt
        closed closedAt stateReason {AUTHOR_FIELDS}
        category {{ name isAnswerable }}
        labels(first: 20) {{ nodes {{ name }} }}
        answer {{ id url body createdAt {AUTHOR_FIELDS} }}
        comments(first: 50) {{
          totalCount pageInfo {{ hasNextPage endCursor }}
          nodes {{ {COMMENT_FIELDS} }}
        }}
      }}
    }}
  }}
}}"""


def sync_discussions(
    client: GitHubClient, store: EntityStore, owner: str, name: str, page_size: int, max_items: int | None
) -> dict[str, int]:
    def complete(node: dict[str, Any]) -> dict[str, Any]:
        if node["comments"]["pageInfo"]["hasNextPage"]:
            node["comments"] = paginate_nested(
                client, node["id"], "Discussion", "comments", COMMENT_FIELDS, node["comments"]
            )
        return node

    return sync_connection(
        client,
        store,
        DISCUSSIONS_QUERY,
        {"owner": owner, "name": name},
        ["repository", "discussions"],
        page_size,
        max_items,
        complete,
    )


def _accepted_answer(node: dict[str, Any], comments: list[dict], ctx: BuildContext) -> dict | None:
    ans = node.get("answer")
    chosen = node.get("answerChosenAt")
    if not ans or (chosen and parse_dt(chosen) > ctx.snapshot):
        return None
    kept = next((c for c in comments if c["url"] == ans["url"]), None)
    if kept:
        return kept
    # The accepted answer is never treated as noise, even if it reads like a "+1".
    return {
        "author": (ans.get("author") or {}).get("login") or "ghost",
        "role": ctx.roles.role(ans.get("author"), ans.get("authorAssociation")),
        "created_at": to_iso(parse_dt(ans["createdAt"])),
        "url": ans["url"],
        "body": clean_markdown(ans.get("body"), ctx.noise),
    }


def build_discussion_record(node: dict[str, Any], ctx: BuildContext) -> tuple[Record | None, str]:
    if parse_dt(node["createdAt"]) > ctx.snapshot:
        return None, "outside_snapshot"

    raw_comments: list[dict[str, Any]] = []
    for c in (node.get("comments") or {}).get("nodes") or []:
        raw_comments.append(c)
        raw_comments.extend((c.get("replies") or {}).get("nodes") or [])
    comments, dropped = filter_comments(raw_comments, ctx)
    asker = (node.get("author") or {}).get("login")

    closed_at = node.get("closedAt") if node.get("closed") else None
    if closed_at and parse_dt(closed_at) > ctx.snapshot:
        closed_at = None
    answer = _accepted_answer(node, comments, ctx)
    if answer:
        resolution, confidence = "accepted_answer", "high"
        if answer not in comments:
            comments = sorted([*comments, answer], key=lambda c: c["created_at"])
    else:
        answer = pick_answer(comments, asker, None)
        if answer is None:
            return None, "no_resolution"
        resolution = "maintainer_reply"
        confidence = "medium" if closed_at and node.get("stateReason") == "RESOLVED" else "low"

    labels = sorted(lbl["name"] for lbl in (node.get("labels") or {}).get("nodes") or [])
    detections = ctx.detector.detect(node.get("title"), node.get("body"))
    question = clean_markdown(node.get("body"), ctx.noise)
    body = render_thread(question, comments, answer, [])
    chosen = node.get("answerChosenAt") if resolution == "accepted_answer" else None
    record = Record(
        id=f"discussion:{node['number']}",
        source_type="discussion",
        url=node["url"],
        title=node["title"].strip(),
        body=body,
        versions=[d.version for d in detections],
        created_at=node["createdAt"],
        updated_at=node["updatedAt"],
        author_role=ctx.roles.role(node.get("author"), node.get("authorAssociation")),
        content_sha256=sha256_text(body),
        metadata={
            "number": node["number"],
            "author": asker,
            "category": (node.get("category") or {}).get("name"),
            "labels": labels,
            "closed_at": to_iso(parse_dt(closed_at)) if closed_at else None,
            "state_reason": node.get("stateReason") if closed_at else None,
            "answer_chosen_at": to_iso(parse_dt(chosen)) if chosen else None,
            "resolution": resolution,
            "answer_confidence": confidence,
            "question": question,
            "answer": answer,
            "linked_prs": [],
            "detected_version": detections[0].version if detections else None,
            "version_detections": [d.to_dict() for d in detections],
            "comments_total": (node.get("comments") or {}).get("totalCount", 0),
            "comments_kept": len(comments),
            "comments_dropped": dict(sorted(dropped.items())),
        },
    )
    return record, resolution


def build_discussion_records(store: EntityStore, ctx: BuildContext) -> tuple[list[Record], dict[str, Any]]:
    records = []
    outcomes: Counter = Counter()
    for node in store:
        rec, outcome = build_discussion_record(node, ctx)
        outcomes[outcome] += 1
        if rec:
            records.append(rec)
    return records, {
        "answer_confidence": dict(sorted(Counter(r.metadata["answer_confidence"] for r in records).items())),
        "cached_nodes": sum(outcomes.values()),
        "kept": len(records),
        "outcomes": dict(sorted(outcomes.items())),
        "with_detected_version": sum(1 for r in records if r.versions),
    }
