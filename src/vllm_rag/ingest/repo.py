"""Git access to the vLLM repo via a blobless bare clone.

A blobless clone has every commit and tree but fetches file contents on demand.
`git archive` batches those fetches; reading files one at a time with `git show` is
orders of magnitude slower, so exports always go through `archive`.
"""

from __future__ import annotations

import io
import logging
import re
import subprocess
import tarfile
from datetime import datetime
from functools import cache
from pathlib import Path

from .schema import parse_dt
from .versions import is_final_release, normalize_tag, version_key

log = logging.getLogger(__name__)

_SUBJECT_PR = re.compile(r"\(#(\d+)\)\s*$")


class RepoError(RuntimeError):
    pass


class VllmRepo:
    def __init__(self, path: Path, remote_url: str) -> None:
        self.path = path
        self.remote_url = remote_url

    def _git(self, *args: str, check: bool = True, binary: bool = False) -> str | bytes:
        proc = subprocess.run(["git", "--git-dir", str(self.path), *args], capture_output=True, check=False)
        if check and proc.returncode != 0:
            raise RepoError(f"git {' '.join(args)}: {proc.stderr.decode(errors='replace').strip()}")
        return proc.stdout if binary else proc.stdout.decode("utf-8", errors="replace")

    def ensure(self, required_tags: list[str], offline: bool = False) -> None:
        if not self.path.exists():
            if offline:
                raise RepoError(f"offline and no clone at {self.path}")
            log.info("cloning %s (blobless, bare) into %s", self.remote_url, self.path)
            self.path.parent.mkdir(parents=True, exist_ok=True)
            subprocess.run(
                ["git", "clone", "--bare", "--filter=blob:none", "--quiet", self.remote_url, str(self.path)],
                check=True,
            )
        missing = [t for t in required_tags if t not in self.tags()]
        if missing:
            if offline:
                raise RepoError(f"offline and tags missing from clone: {missing}")
            log.info("fetching tags (missing: %s)", missing)
            self._git("fetch", "--tags", "--quiet", "origin")
            self.tags.cache_clear()
            still = [t for t in required_tags if t not in self.tags()]
            if still:
                raise RepoError(f"tags not found upstream: {still}")

    @cache  # noqa: B019 - one repo object per run
    def tags(self) -> dict[str, tuple[str, datetime]]:
        """tag -> (peeled commit sha, commit date).

        Names come from `refname:lstrip=2`, not `refname:short`: when a branch shares a tag's
        name (vLLM has branches v0.8.0..v0.8.5), `short` disambiguates to "tags/v0.8.0",
        which silently dropped those releases from the index.
        """
        fmt = (
            "%(refname:lstrip=2)%09"
            "%(if)%(*objectname)%(then)%(*objectname)%(else)%(objectname)%(end)%09"
            "%(if)%(*committerdate)%(then)%(*committerdate:iso-strict)%(else)%(committerdate:iso-strict)%(end)"
        )
        out = {}
        for line in str(self._git("for-each-ref", f"--format={fmt}", "refs/tags")).splitlines():
            name, sha, date = line.split("\t")
            if date:
                out[name] = (sha, parse_dt(date))
        return out

    def known_releases(self, before: datetime) -> set[str]:
        """Normalized final-release versions whose tagged commit is <= `before`."""
        return {normalize_tag(t) for t, (_, d) in self.tags().items() if is_final_release(t) and d <= before}

    def tag_date(self, tag: str) -> datetime:
        return self.tags()[tag][1]

    def ls_tree(self, tag: str) -> set[str]:
        return set(str(self._git("ls-tree", "-r", "--name-only", _tag_ref(tag))).splitlines())

    def export(self, tag: str, paths: list[str], dest: Path) -> None:
        """Extract `paths` (files or directories) at `tag` into `dest`."""
        if not paths:
            return
        data = self._git("archive", "--format=tar", _tag_ref(tag), "--", *paths, binary=True)
        dest.mkdir(parents=True, exist_ok=True)
        with tarfile.open(fileobj=io.BytesIO(data)) as tar:
            tar.extractall(dest, filter="data")

    def read_file(self, tag: str, path: str) -> str | None:
        out = self._git("show", f"{_tag_ref(tag)}:{path}", check=False)
        return out or None

    @cache  # noqa: B019
    def _release_index(self, known: frozenset[str]) -> tuple[dict[str, str], dict[int, str]]:
        """(commit sha -> first release containing it, PR number -> first release shipping it).

        One `git log <tag> ^<every lower tag>` per release: the commits each release
        introduces. ~100 git calls total, versus one `git tag --contains` (~0.2 s) per lookup.

        The PR map comes from squash-merge subjects ("... (#123)"). A fix cherry-picked onto a
        patch-release branch is a different commit with the same subject, so it ships in
        e.g. v0.15.1 while its merge commit on main first appears in v0.16.0.
        """
        tags = sorted(
            (t for t in self.tags() if is_final_release(t) and normalize_tag(t) in known),
            key=lambda t: version_key(normalize_tag(t)),
        )
        commits: dict[str, str] = {}
        prs: dict[int, str] = {}
        for i, tag in enumerate(tags):
            spec = "\n".join([_tag_ref(tag), *(f"^{_tag_ref(t)}" for t in tags[:i])]) + "\n"
            proc = subprocess.run(
                ["git", "--git-dir", str(self.path), "log", "--stdin", "--format=%H%x09%s"],
                input=spec.encode(),
                capture_output=True,
                check=True,
            )
            version = normalize_tag(tag)
            for line in proc.stdout.decode(errors="replace").splitlines():
                sha, _, subject = line.partition("\t")
                commits.setdefault(sha, version)
                m = _SUBJECT_PR.search(subject)
                if m:
                    prs.setdefault(int(m.group(1)), version)
        log.info("release index: %d commits, %d PRs across %d releases", len(commits), len(prs), len(tags))
        return commits, prs

    def release_for_pr(self, number: int, known: frozenset[str]) -> str | None:
        """First known release whose history has a commit with subject "... (#number)"."""
        return self._release_index(known)[1].get(number)

    @cache  # noqa: B019
    def release_for_commit(self, sha: str, known: frozenset[str]) -> tuple[str | None, str]:
        """Map a commit to a release.

        Returns (version, how): the first known release containing the commit
        ("contained"), else the latest known release that is an ancestor ("after"),
        else (None, "unknown") when the commit isn't in the repo (e.g. a fork build).
        """
        full = str(self._git("rev-parse", "--verify", "--quiet", f"{sha}^{{commit}}", check=False)).strip()
        if not full:
            return None, "unknown"
        version = self._release_index(known)[0].get(full)
        if version:
            return version, "contained"
        merged = [
            normalize_tag(t)
            for t in str(
                self._git(
                    "for-each-ref", "--format=%(refname:lstrip=2)", "--merged", full, "refs/tags", check=False
                )
            ).split()
            if is_final_release(t) and normalize_tag(t) in known
        ]
        if merged:
            return max(merged, key=version_key), "after"
        return None, "unknown"


def _tag_ref(tag: str) -> str:
    """Fully qualified, so a branch with the same name can never shadow the tag."""
    return tag if tag.startswith("refs/") else f"refs/tags/{tag}"
