"""Docs ingestion: render every docs page at every pinned tag, dedup identical content.

One record per (page path, rendered content). `versions` lists every pinned tag where the
page rendered byte-identically, so the corpus stays deduplicated and still answers
"what did the docs say in v0.29?" by filtering on `versions`.

`created_at`/`updated_at` are the commit dates of the first/last pinned tag carrying that
exact content (per-page git history isn't meaningful for snippet-assembled pages and is
slow on a blobless clone).
"""

from __future__ import annotations

import logging
import re
from fnmatch import fnmatch
from pathlib import Path
from typing import Any

from .config import CorpusConfig
from .engine_args import render_engine_args
from .mkdocs_render import VERSION_TOKEN, page_url, render_page, snippet_paths
from .repo import VllmRepo
from .schema import Record, sha256_text, to_iso
from .versions import normalize_tag, version_key

log = logging.getLogger(__name__)


def excluded(path: str, globs: list[str]) -> bool:
    for g in globs:
        if fnmatch(path, g) or ("**/" in g and fnmatch(path, g.replace("**/", ""))):
            return True
    return False


# Bump when export_tag_sources starts exporting more paths, to refresh cached exports.
SOURCES_VERSION = "2"
# Sources for reconstructing build-time generated blocks (see engine_args.py).
GENERATOR_SOURCES = ["vllm/engine/arg_utils.py", "vllm/config"]


def export_tag_sources(repo: VllmRepo, tag: str, dest: Path) -> Path:
    """Export docs/, files reachable through snippet includes, and generator sources at `tag`."""
    marker = dest / ".complete"
    if marker.exists() and marker.read_text() == f"{tag} v{SOURCES_VERSION}":
        return dest
    log.info("exporting docs sources for %s", tag)
    repo.export(tag, ["docs"], dest)
    tree = repo.ls_tree(tag)
    repo.export(
        tag, [p for p in GENERATOR_SOURCES if any(t == p or t.startswith(p + "/") for t in tree)], dest
    )
    exported: set[str] = set()
    pending = {p for f in dest.rglob("*.md") for p in snippet_paths(f.read_text(errors="replace"))}
    while True:
        new = sorted(p for p in pending - exported if p in tree and not (dest / p).exists())
        if not new:
            break
        repo.export(tag, new, dest)
        exported.update(new)
        pending = set()
        for p in new:
            pending |= snippet_paths((dest / p).read_text(errors="replace"))
    marker.write_text(f"{tag} v{SOURCES_VERSION}")
    return dest


def generated_blocks(root: Path) -> tuple[dict[str, str], dict[str, Any]]:
    """Rebuild `gen:` blocks that can be derived from source at this tag."""

    def read(path: str) -> str | None:
        f = root / path
        return f.read_text(errors="replace") if f.is_file() else None

    config_paths = sorted(p.relative_to(root).as_posix() for p in (root / "vllm/config").rglob("*.py"))
    try:
        md, stats = render_engine_args(read, config_paths)
    except (FileNotFoundError, SyntaxError) as exc:
        log.warning("engine-args not reconstructed for %s: %s", root.name, exc)
        return {}, {}
    return {"engine-args": md}, {k: v for k, v in stats.items() if k != "unresolved_fields"} | {
        "unresolved_fields": len(stats["unresolved_fields"])
    }


def build_docs_records(
    tag_sources: dict[str, Path],
    tag_dates: dict[str, Any],
    exclude_globs: list[str],
    site_url: str,
    min_body_chars: int,
) -> tuple[list[Record], dict[str, Any]]:
    groups: dict[tuple[str, str], dict[str, Any]] = {}
    stats: dict[str, Any] = dict.fromkeys(
        ("excluded_by_glob", "dropped_stub", "pages_with_missing_includes", "pages_with_generated_omitted"), 0
    )
    per_tag: dict[str, int] = {}

    for tag, root in sorted(tag_sources.items(), key=lambda kv: version_key(kv[0])):

        def read(path: str, root: Path = root) -> str | None:
            f = root / path
            return f.read_text(errors="replace") if f.is_file() else None

        generated, gen_stats = generated_blocks(root)
        if gen_stats:
            stats.setdefault("engine_args_reconstruction", {})[tag] = gen_stats
        pages = sorted(p.relative_to(root).as_posix() for p in (root / "docs").rglob("*.md"))
        kept = 0
        for repo_path in pages:
            if excluded(repo_path, exclude_globs):
                stats["excluded_by_glob"] += 1
                continue
            page_rel = repo_path.removeprefix("docs/")
            res = render_page(read(repo_path) or "", page_rel, read, site_url, generated)
            if len(re.sub(r"\s+", "", res.body)) < min_body_chars:
                stats["dropped_stub"] += 1
                continue
            if res.missing_includes:
                stats["pages_with_missing_includes"] += 1
            if res.generated_omitted:
                stats["pages_with_generated_omitted"] += 1
            digest = sha256_text(res.body)
            g = groups.setdefault(
                (page_rel, digest),
                {"res": res, "tags": [], "page_rel": page_rel, "repo_path": repo_path},
            )
            g["tags"].append(tag)
            kept += 1
        per_tag[tag] = kept

    records = []
    for (page_rel, digest), g in groups.items():
        tags = sorted(g["tags"], key=version_key)
        latest = tags[-1]
        body = g["res"].body.replace(VERSION_TOKEN, latest)
        top = page_rel.split("/")[0] if "/" in page_rel else "home"
        records.append(
            Record(
                id=f"docs:{page_rel}@{digest[:12]}",
                source_type="docs",
                url=page_url(page_rel, site_url).replace(VERSION_TOKEN, latest),
                title=g["res"].title,
                body=body,
                versions=[normalize_tag(t) for t in tags],
                created_at=to_iso(tag_dates[tags[0]]),
                updated_at=to_iso(tag_dates[latest]),
                author_role="maintainer",
                content_sha256=sha256_text(body),
                metadata={
                    "path": g["repo_path"],
                    "section": top,
                    "tags": tags,
                    "render_sha256": digest,
                    "includes": sorted(g["res"].includes),
                    "missing_includes": sorted(set(g["res"].missing_includes)),
                    "generated_omitted": sorted(set(g["res"].generated_omitted)),
                    "generated_reconstructed": sorted(set(g["res"].generated_reconstructed)),
                },
            )
        )
    stats["pages_per_tag"] = per_tag
    stats["unique_records"] = len(records)
    stats["page_versions_total"] = sum(per_tag.values())
    return records, dict(stats)


def ingest_docs(cfg: CorpusConfig, repo: VllmRepo, tags: list[str]) -> tuple[list[Record], dict]:
    sources = {tag: export_tag_sources(repo, tag, cfg.paths.cache_dir / "docs_src" / tag) for tag in tags}
    dates = {tag: repo.tag_date(tag) for tag in tags}
    records, stats = build_docs_records(
        sources, dates, cfg.docs.exclude_globs, cfg.docs.site_url, cfg.docs.min_body_chars
    )
    stats["tags"] = tags
    stats["tag_commits"] = {t: repo.tags()[t][0] for t in tags}
    return records, stats
