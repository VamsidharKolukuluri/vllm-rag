"""Release notes from the GitHub Releases REST API.

One record per final release. The auto-generated "What's Changed" PR list is kept (it's the
best record of *when* behaviour changed) but compacted from
"* Fix X by @user in https://github.com/vllm-project/vllm/pull/123" to "* Fix X (#123)".
The "New Contributors" section is dropped.
"""

from __future__ import annotations

import re
from datetime import datetime
from typing import Any

from .github_client import GitHubClient
from .noise import strip_html_comments
from .schema import Record, parse_dt, sha256_text, to_iso
from .versions import is_final_release, normalize_tag

_PR_LINE = re.compile(
    r"\s+by\s+@[\w\[\]-]+(?:\s*,\s*@[\w\[\]-]+)*\s+in\s+(?:https://github\.com/[\w.-]+/[\w.-]+/pull/(\d+)|#(\d+))"
)
_FULL_CHANGELOG = re.compile(r"^\*\*Full Changelog\*\*:\s*(\S+)\s*$", re.MULTILINE)
_PR_REF = re.compile(r"\(#\d+\)")


def fetch_releases(client: GitHubClient, repo: str) -> list[dict[str, Any]]:
    return list(client.rest_paginate(f"/repos/{repo}/releases"))


def clean_release_body(body: str | None) -> tuple[str, str | None]:
    text = strip_html_comments((body or "").replace("\r\n", "\n"))
    compare_url = None
    m = _FULL_CHANGELOG.search(text)
    if m:
        compare_url = m.group(1)
        text = _FULL_CHANGELOG.sub("", text)
    out: list[str] = []
    skipping = False
    for line in text.split("\n"):
        heading = re.match(r"^(#{1,6})\s+(.*)$", line)
        if heading:
            skipping = heading.group(2).strip().lower().startswith("new contributors")
            if skipping:
                continue
        if skipping:
            continue
        out.append(_PR_LINE.sub(lambda m: f" (#{m.group(1) or m.group(2)})", line).rstrip())
    cleaned = re.sub(r"\n{3,}", "\n\n", "\n".join(out)).strip()
    return cleaned, compare_url


def build_release_records(
    releases: list[dict[str, Any]], snapshot: datetime, include_prereleases: bool
) -> tuple[list[Record], dict[str, int]]:
    stats = {"fetched": len(releases), "draft": 0, "after_snapshot": 0, "prerelease": 0, "kept": 0}
    records = []
    for r in releases:
        tag = r["tag_name"]
        if r.get("draft") or not r.get("published_at"):
            stats["draft"] += 1
            continue
        published = parse_dt(r["published_at"])
        if published > snapshot:
            stats["after_snapshot"] += 1
            continue
        # GitHub's prerelease flag is unreliable for vLLM (e.g. v0.33.0rc3 is not flagged),
        # so the tag format decides.
        if not include_prereleases and (r.get("prerelease") or not is_final_release(tag)):
            stats["prerelease"] += 1
            continue
        body, compare_url = clean_release_body(r.get("body"))
        records.append(
            Record(
                id=f"release:{tag}",
                source_type="release_notes",
                url=r["html_url"],
                title=(r.get("name") or tag).strip(),
                body=body,
                versions=[normalize_tag(tag)],
                created_at=to_iso(published),
                updated_at=to_iso(published),
                author_role="maintainer",  # only users with write access can publish releases
                content_sha256=sha256_text(body),
                metadata={
                    "tag": tag,
                    "prerelease_flag": bool(r.get("prerelease")),
                    "compare_url": compare_url,
                    "pr_refs": len(_PR_REF.findall(body)),
                    "target_commitish": r.get("target_commitish"),
                },
            )
        )
        stats["kept"] += 1
    return records, stats
