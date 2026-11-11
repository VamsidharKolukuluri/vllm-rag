"""Commit -> release mapping against a tiny local git repo (no network)."""

import subprocess
from datetime import UTC, datetime

import pytest

from vllm_rag.ingest.repo import VllmRepo


def git(cwd, *args):
    return subprocess.run(
        ["git", "-c", "user.name=t", "-c", "user.email=t@t", *args],
        cwd=cwd,
        check=True,
        capture_output=True,
        text=True,
    ).stdout.strip()


@pytest.fixture
def repo(tmp_path):
    #   A (v0.1.0) -- B -- C (v0.2.0) -- E (nightly, untagged)
    #    \
    #     D (v0.1.1, release branch)        rc tag on B must be ignored
    git(tmp_path, "init", "-q", "-b", "main")
    shas = {}

    def commit(name):
        git(tmp_path, "commit", "-q", "--allow-empty", "-m", name)
        shas[name] = git(tmp_path, "rev-parse", "HEAD")

    commit("A")
    git(tmp_path, "tag", "v0.1.0")
    commit("B")
    git(tmp_path, "tag", "v0.2.0rc1")
    commit("C")
    git(tmp_path, "tag", "v0.2.0")
    commit("E")
    git(tmp_path, "checkout", "-q", "-b", "release", "v0.1.0")
    commit("D")
    git(tmp_path, "tag", "v0.1.1")
    r = VllmRepo(tmp_path / ".git", "unused")
    known = frozenset(r.known_releases(datetime(2100, 1, 1, tzinfo=UTC)))
    return r, known, shas


def test_known_releases_exclude_rc(repo):
    _, known, _ = repo
    assert known == {"0.1.0", "0.1.1", "0.2.0"}


def test_first_release_containing_commit(repo):
    r, known, s = repo
    assert r.release_for_commit(s["A"], known) == ("0.1.0", "contained")
    assert r.release_for_commit(s["B"], known) == ("0.2.0", "contained")  # rc tag ignored
    assert r.release_for_commit(s["C"][:9], known) == ("0.2.0", "contained")  # short sha
    assert r.release_for_commit(s["D"], known) == ("0.1.1", "contained")


def test_nightly_after_last_release_and_unknown_sha(repo):
    r, known, s = repo
    assert r.release_for_commit(s["E"], known) == ("0.2.0", "after")
    assert r.release_for_commit("deadbeefdeadbeef", known) == (None, "unknown")


def test_branch_named_like_a_tag_does_not_hide_the_release(tmp_path):
    # vLLM has branches v0.8.0..v0.8.5 next to the tags. `refname:short` printed those tags as
    # "tags/v0.8.0", so they fell out of the index and their commits mapped to a later release.
    #   A (v0.1.0) -- B (v0.2.0) -- C (v0.3.0);  branch "v0.2.0" points at C, not B
    git(tmp_path, "init", "-q", "-b", "main")
    shas = {}
    for name, tag in (("A", "v0.1.0"), ("B", "v0.2.0"), ("C", "v0.3.0")):
        git(tmp_path, "commit", "-q", "--allow-empty", "-m", name)
        shas[name] = git(tmp_path, "rev-parse", "HEAD")
        git(tmp_path, "tag", tag)
    git(tmp_path, "branch", "v0.2.0", shas["C"])
    r = VllmRepo(tmp_path / ".git", "unused")
    assert "v0.2.0" in r.tags() and r.tags()["v0.2.0"][0] == shas["B"]
    known = frozenset(r.known_releases(datetime(2100, 1, 1, tzinfo=UTC)))
    assert known == {"0.1.0", "0.2.0", "0.3.0"}
    assert r.release_for_commit(shas["B"], known) == ("0.2.0", "contained")
    assert r.release_for_commit(shas["C"], known) == ("0.3.0", "contained")


def test_cherry_picked_pr_maps_to_the_patch_release(tmp_path):
    # A fix merged to main after v0.1.0 and cherry-picked onto the release branch ships in
    # v0.1.1, while its merge commit on main first appears in v0.2.0.
    #   A (v0.1.0) -- F "Fix (#7)" -- C (v0.2.0)
    #    \
    #     F' "Fix (#7)" (v0.1.1)
    git(tmp_path, "init", "-q", "-b", "main")
    git(tmp_path, "commit", "-q", "--allow-empty", "-m", "A (#1)")
    git(tmp_path, "tag", "v0.1.0")
    git(tmp_path, "commit", "-q", "--allow-empty", "-m", "Fix (#7)")
    fix = git(tmp_path, "rev-parse", "HEAD")
    git(tmp_path, "commit", "-q", "--allow-empty", "-m", "C")
    git(tmp_path, "tag", "v0.2.0")
    git(tmp_path, "checkout", "-q", "-b", "release", "v0.1.0")
    git(
        tmp_path,
        "commit",
        "-q",
        "--allow-empty",
        "-m",
        "Fix (#7)",
        "-m",
        f"(cherry picked from commit {fix})",
    )
    git(tmp_path, "tag", "v0.1.1")
    r = VllmRepo(tmp_path / ".git", "unused")
    known = frozenset(r.known_releases(datetime(2100, 1, 1, tzinfo=UTC)))
    assert r.release_for_commit(fix, known) == ("0.2.0", "contained")
    assert r.release_for_pr(7, known) == "0.1.1"
    assert r.release_for_pr(1, known) == "0.1.0"
    assert r.release_for_pr(99, known) is None
