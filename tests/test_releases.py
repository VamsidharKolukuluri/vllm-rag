from datetime import UTC, datetime

from vllm_rag.ingest.releases import build_release_records, clean_release_body

from .conftest import load_fixture

SNAPSHOT = datetime(2026, 11, 10, tzinfo=UTC)


def test_recorded_releases_filtering():
    # Recorded from the live API: v0.33.0rc3 is NOT flagged prerelease by GitHub.
    raw = load_fixture("releases_recorded.json")
    assert next(r for r in raw if r["tag_name"] == "v0.33.0rc3")["prerelease"] is False
    records, stats = build_release_records(raw, SNAPSHOT, include_prereleases=False)
    assert sorted(r.id for r in records) == ["release:v0.27.1", "release:v0.32.0"]
    assert stats["prerelease"] == 1
    v32 = next(r for r in records if r.id == "release:v0.32.0")
    assert v32.versions == ["0.32.0"] and v32.author_role == "maintainer"
    assert "## Highlights" in v32.body and "\r" not in v32.body
    assert v32.metadata["pr_refs"] > 50


def test_release_after_snapshot_excluded():
    raw = load_fixture("releases_recorded.json")
    records, stats = build_release_records(raw, datetime(2026, 10, 1, tzinfo=UTC), False)
    assert [r.id for r in records] == ["release:v0.27.1"]
    assert stats["after_snapshot"] == 2  # v0.32.0 and v0.33.0rc3


def test_clean_release_body_compacts_pr_lines_and_drops_new_contributors():
    body = (
        "## What's Changed\n"
        "* [Bugfix] Fix X by @alice in https://github.com/vllm-project/vllm/pull/123\n"
        "* [Doc] Y by @bob, @carol in #456\n\n"
        "## New Contributors\n* @dave made their first contribution in #789\n\n"
        "**Full Changelog**: https://github.com/vllm-project/vllm/compare/v0.1.0...v0.2.0\n"
    )
    cleaned, compare = clean_release_body(body)
    assert cleaned == "## What's Changed\n* [Bugfix] Fix X (#123)\n* [Doc] Y (#456)"
    assert compare == "https://github.com/vllm-project/vllm/compare/v0.1.0...v0.2.0"
