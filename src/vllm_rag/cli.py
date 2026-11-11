"""`vllm-rag` CLI. Phase 1: `vllm-rag ingest {docs,releases,issues,discussions,eval-pool,all}`."""

from __future__ import annotations

import json
import logging
from functools import cached_property
from pathlib import Path
from typing import Annotated

import typer

from .ingest.config import CorpusConfig, load_config
from .ingest.discussions import build_discussion_records, sync_discussions
from .ingest.docs import ingest_docs
from .ingest.eval_pool import build_eval_candidates
from .ingest.github_client import GitHubClient
from .ingest.issues import BuildContext, build_issue_records, sync_issues
from .ingest.manifest import update_manifest
from .ingest.noise import NoiseOptions
from .ingest.releases import build_release_records, fetch_releases
from .ingest.repo import VllmRepo
from .ingest.roles import RoleClassifier, parse_codeowners
from .ingest.schema import to_iso, write_records
from .ingest.store import EntityStore
from .ingest.versions import VersionDetector

app = typer.Typer(no_args_is_help=True, add_completion=False)
ingest_app = typer.Typer(no_args_is_help=True, help="Build the versioned corpus.")
app.add_typer(ingest_app, name="ingest")
log = logging.getLogger("vllm_rag")


class Runtime:
    def __init__(self, cfg: CorpusConfig, offline: bool) -> None:
        self.cfg = cfg
        self.offline = offline
        self.out = cfg.paths.out_dir

    @cached_property
    def client(self) -> GitHubClient:
        return GitHubClient(self.cfg.paths.cache_dir, offline=self.offline)

    @cached_property
    def repo(self) -> VllmRepo:
        repo = VllmRepo(self.cfg.paths.repo_dir, f"https://github.com/{self.cfg.repo}.git")
        required = list(self.cfg.docs.tags)
        if self.cfg.issues.codeowners_tag:
            required.append(self.cfg.issues.codeowners_tag)
        repo.ensure(required, offline=self.offline)
        return repo

    @cached_property
    def build_ctx(self) -> BuildContext:
        cfg = self.cfg
        known = frozenset(self.repo.known_releases(cfg.snapshot_date))

        def commit_release(sha: str) -> tuple[str | None, str]:
            return self.repo.release_for_commit(sha, known)

        codeowners = set()
        if cfg.issues.codeowners_tag:
            codeowners = parse_codeowners(
                self.repo.read_file(cfg.issues.codeowners_tag, ".github/CODEOWNERS")
            )
        self.codeowners_count = len(codeowners)
        return BuildContext(
            repo=cfg.repo,
            snapshot=cfg.snapshot_date,
            roles=RoleClassifier(cfg.issues.maintainer_associations, codeowners),
            detector=VersionDetector(set(known), commit_release),
            noise=NoiseOptions(cfg.noise.traceback_keep_frames, cfg.noise.max_code_block_lines),
            claim_max_chars=cfg.noise.claim_comment_max_chars,
            exclude_labels=set(cfg.issues.exclude_labels),
            commit_release=commit_release,
        )

    def store(self, kind: str) -> EntityStore:
        return EntityStore(self.cfg.paths.cache_dir / "graphql" / kind)


def _rt(ctx: typer.Context) -> Runtime:
    return ctx.obj


def _report(name: str, stats: dict) -> None:
    typer.echo(f"[{name}] " + json.dumps(stats, sort_keys=True))


@ingest_app.callback()
def main(
    ctx: typer.Context,
    config: Annotated[Path, typer.Option(help="Pinned corpus config.")] = Path("config/corpus.yaml"),
    offline: Annotated[
        bool, typer.Option(help="No network: build only from the on-disk cache and clone.")
    ] = False,
    verbose: Annotated[bool, typer.Option("--verbose", "-v")] = False,
) -> None:
    logging.basicConfig(
        level=logging.DEBUG if verbose else logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )
    logging.getLogger("httpx").setLevel(logging.WARNING)
    ctx.obj = Runtime(load_config(config), offline)


TagsOpt = Annotated[
    str | None, typer.Option(help="Comma-separated tag override (slice runs), e.g. v0.31.0,v0.32.0")
]
MaxOpt = Annotated[
    int | None, typer.Option(help="Fetch at most N nodes (slice run; does not advance the watermark)")
]
NoFetchOpt = Annotated[bool, typer.Option(help="Skip the API; rebuild from cached nodes only.")]


@ingest_app.command()
def docs(ctx: typer.Context, tags: TagsOpt = None) -> None:
    """Render docs pages at each pinned tag; dedupe identical pages across versions."""
    rt = _rt(ctx)
    tag_list = [t.strip() for t in tags.split(",")] if tags else rt.cfg.docs.tags
    rt.repo.ensure(tag_list, offline=rt.offline)
    records, stats = ingest_docs(rt.cfg, rt.repo, tag_list)
    n = write_records(rt.out / "docs.jsonl", records)
    stats["slice"] = tag_list != rt.cfg.docs.tags
    update_manifest(rt.out, rt.cfg, "docs", stats)
    _report("docs", {"records": n, **{k: stats[k] for k in ("tags", "page_versions_total")}})


@ingest_app.command()
def releases(ctx: typer.Context) -> None:
    """Release notes from GitHub Releases (final releases only)."""
    rt = _rt(ctx)
    raw = fetch_releases(rt.client, rt.cfg.repo)
    records, stats = build_release_records(raw, rt.cfg.snapshot_date, rt.cfg.releases.include_prereleases)
    write_records(rt.out / "release_notes.jsonl", records)
    update_manifest(rt.out, rt.cfg, "release_notes", stats)
    _report("releases", stats)


def _eval_pool(rt: Runtime) -> None:
    _, stats = build_eval_candidates(rt.out, rt.cfg.eval.cutoff_date)
    stats["cutoff_date"] = to_iso(rt.cfg.eval.cutoff_date)
    update_manifest(rt.out, rt.cfg, "eval_candidates", stats)
    _report("eval-pool", stats)


@ingest_app.command()
def issues(ctx: typer.Context, max_issues: MaxOpt = None, no_fetch: NoFetchOpt = False) -> None:
    """Closed issues resolved by a maintainer answer or a merged PR."""
    rt = _rt(ctx)
    store = rt.store("issues")
    sync = {}
    if not (no_fetch or rt.offline):
        sync = sync_issues(rt.client, store, rt.cfg.owner, rt.cfg.name, rt.cfg.issues.page_size, max_issues)
        _report("issues-sync", sync)
    records, stats = build_issue_records(store, rt.build_ctx)
    write_records(rt.out / "issues.jsonl", records)
    stats["watermark"] = store.watermark
    stats["complete_crawl"] = store.watermark is not None  # False => built from a --max-* slice
    stats["codeowners_logins"] = rt.codeowners_count
    update_manifest(rt.out, rt.cfg, "issues", stats)
    _report("issues", stats)
    _eval_pool(rt)


@ingest_app.command()
def discussions(ctx: typer.Context, max_discussions: MaxOpt = None, no_fetch: NoFetchOpt = False) -> None:
    """Discussions answered by an accepted answer or a maintainer reply."""
    rt = _rt(ctx)
    store = rt.store("discussions")
    sync = {}
    if not (no_fetch or rt.offline):
        sync = sync_discussions(
            rt.client, store, rt.cfg.owner, rt.cfg.name, rt.cfg.discussions.page_size, max_discussions
        )
        _report("discussions-sync", sync)
    records, stats = build_discussion_records(store, rt.build_ctx)
    write_records(rt.out / "discussions.jsonl", records)
    stats["watermark"] = store.watermark
    stats["complete_crawl"] = store.watermark is not None  # False => built from a --max-* slice
    update_manifest(rt.out, rt.cfg, "discussions", stats)
    _report("discussions", stats)
    _eval_pool(rt)


@ingest_app.command("eval-pool")
def eval_pool(ctx: typer.Context) -> None:
    """Rebuild eval_candidates.jsonl from existing issue/discussion outputs."""
    _eval_pool(_rt(ctx))


@ingest_app.command("all")
def all_(
    ctx: typer.Context,
    tags: TagsOpt = None,
    max_issues: MaxOpt = None,
    max_discussions: MaxOpt = None,
    no_fetch: NoFetchOpt = False,
) -> None:
    """docs + releases + issues + discussions + eval pool."""
    docs(ctx, tags=tags)
    releases(ctx)  # offline: served from the REST cache
    issues(ctx, max_issues=max_issues, no_fetch=no_fetch)
    discussions(ctx, max_discussions=max_discussions, no_fetch=no_fetch)
    rt = _rt(ctx)
    if not rt.offline and "client" in rt.__dict__:
        typer.echo(f"[http] {json.dumps(rt.client.stats, sort_keys=True)}")


if __name__ == "__main__":
    app()
