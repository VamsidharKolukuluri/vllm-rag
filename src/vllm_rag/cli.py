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


def load_dotenv(path: Path = Path(".env")) -> None:
    """KEY=value lines from the gitignored .env (GITHUB_TOKEN, ANTHROPIC_API_KEY); the real
    environment wins."""
    if not path.is_file():
        return
    import os

    for line in path.read_text().splitlines():
        key, sep, value = line.strip().removeprefix("export ").partition("=")
        if sep and key and not key.startswith("#"):
            os.environ.setdefault(key.strip(), value.strip().strip("'\""))


@app.callback()
def _app(ctx: typer.Context) -> None:
    load_dotenv()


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

        def pr_release(number: int) -> str | None:
            return self.repo.release_for_pr(number, known)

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
            pr_release=pr_release,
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


# --------------------------------------------------------------------- Phase 2

index_app = typer.Typer(no_args_is_help=True, help="Chunk the corpus and build retrieval indexes.")
eval_app = typer.Typer(no_args_is_help=True, help="Build eval sets and run retrieval evals.")
app.add_typer(index_app, name="index")
app.add_typer(eval_app, name="eval")
lc_app = typer.Typer(no_args_is_help=True, help="The retrieval pipeline rebuilt with LangChain.")
app.add_typer(lc_app, name="lc")
RagConfigOpt = Annotated[
    Path, typer.Option("--config", help="RAG config (config/rag.yaml or an experiment YAML).")
]


def _rag(config: Path):
    from .rag.config import load_rag_config

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    for noisy in ("httpx", "sentence_transformers", "huggingface_hub", "bm25s"):
        logging.getLogger(noisy).setLevel(logging.WARNING)
    return load_rag_config(config)


@index_app.command("build")
def index_build(config: RagConfigOpt = Path("config/rag.yaml")) -> None:
    """Chunk the corpus (token-sized) and build BM25 + dense indexes. Unchanged stages are skipped."""
    from .rag.build import build_index

    manifest = build_index(_rag(config))
    typer.echo(json.dumps({k: manifest[k] for k in ("chunks", "dense") if k in manifest}, indent=1))


CorpusConfigOpt = Annotated[Path, typer.Option(help="Phase 1 config (for the vLLM clone)")]


def _mkdocs_yaml(corpus_config: Path) -> str | None:
    """mkdocs.yaml at the newest pinned tag: its redirect map resolves old docs URLs."""
    corpus_cfg = load_config(corpus_config)
    repo = VllmRepo(corpus_cfg.paths.repo_dir, f"https://github.com/{corpus_cfg.repo}.git")
    return repo.read_file(corpus_cfg.docs.tags[-1], "mkdocs.yaml")


@eval_app.command("build-sets")
def eval_build_sets(
    config: RagConfigOpt = Path("config/rag.yaml"),
    corpus_config: CorpusConfigOpt = Path("config/corpus.yaml"),
) -> None:
    """Derive eval sets from the corpus and write the hand-labelling sheet."""
    from .evals.datasets import build_eval_sets

    cfg = _rag(config)
    mkdocs_yaml = _mkdocs_yaml(corpus_config)
    stats = build_eval_sets(
        cfg.corpus_dir,
        cfg.eval_dir,
        cfg.seed,
        {name: s.max for name, s in cfg.evals.sets.items()},
        cfg.evals.max_query_chars,
        mkdocs_yaml,
        cfg.evals.label_sheet_size,
    )
    typer.echo(json.dumps(stats, indent=1))


@eval_app.command("build-fresh-sheet")
def eval_build_fresh_sheet(
    exclude: Annotated[Path, typer.Option(help="Sheet whose questions are already used")] = Path(
        "data/eval/label_sheet.csv"
    ),
    size: Annotated[int, typer.Option(help="Questions to draw")] = 250,
    seed: Annotated[int, typer.Option(help="Sampling seed")] = 20261115,
    config: RagConfigOpt = Path("config/experiments/fresh_rag.yaml"),
) -> None:
    """A second label sheet from eval candidates not in `exclude` (same stratified sampler),
    written to <eval_dir>/label_sheet.csv; refuses to overwrite an existing sheet (ANS-10b)."""
    import random

    from .evals.datasets import build_label_sheet, write_label_sheet
    from .evals.labels import read_sheet
    from .ingest.schema import read_jsonl

    cfg = _rag(config)
    out = cfg.eval_dir / "label_sheet.csv"
    if out.exists():
        raise typer.BadParameter(f"{out} exists; move it away first")
    used = {r["id"] for r in read_sheet(exclude)}
    pool = [c for c in read_jsonl(cfg.corpus_dir / "eval_candidates.jsonl") if c["id"] not in used]
    sheet = build_label_sheet(pool, size, random.Random(seed))
    out.parent.mkdir(parents=True, exist_ok=True)
    write_label_sheet(sheet, out)
    overlap = used & {r["id"] for r in sheet}
    typer.echo(json.dumps({"rows": len(sheet), "pool": len(pool), "overlap": len(overlap), "path": str(out)}))


@eval_app.command("suggest-candidates")
def eval_suggest_candidates(
    config: RagConfigOpt = Path("config/rag.yaml"),
    per_retriever: Annotated[int, typer.Option(help="Top sources per retriever per source type")] = 3,
) -> None:
    """Fill the label sheet's `candidates` column with pooled BM25 + dense sources (unlabelled rows only)."""
    from .evals.labels import suggest_candidates

    cfg = _rag(config)
    typer.echo(json.dumps(suggest_candidates(cfg, cfg.eval_dir / "label_sheet.csv", per_retriever)))


@eval_app.command("import-labels")
def eval_import_labels(
    config: RagConfigOpt = Path("config/rag.yaml"),
    corpus_config: CorpusConfigOpt = Path("config/corpus.yaml"),
) -> None:
    """Validate the filled label sheet and write data/eval/labelled.jsonl (exit 1 on errors)."""
    from .evals.datasets import docs_path_resolver, load_redirects
    from .evals.labels import import_labels, read_sheet
    from .ingest.schema import read_jsonl, write_jsonl

    cfg = _rag(config)
    docs = read_jsonl(cfg.corpus_dir / "docs.jsonl")
    doc_paths = {d["metadata"]["path"] for d in docs}
    record_ids = {
        r["id"]
        for name in ("issues", "discussions", "release_notes")
        for r in read_jsonl(cfg.corpus_dir / f"{name}.jsonl")
    }
    resolve = docs_path_resolver(
        {p.removeprefix("docs/") for p in doc_paths}, load_redirects(_mkdocs_yaml(corpus_config))
    )
    items, result = import_labels(
        read_sheet(cfg.eval_dir / "label_sheet.csv"),
        {c["id"]: c for c in read_jsonl(cfg.corpus_dir / "eval_candidates.jsonl")},
        doc_paths,
        record_ids,
        resolve,
        cfg.evals.max_query_chars,
    )
    write_jsonl(cfg.eval_dir / "labelled.jsonl", items)
    typer.echo(json.dumps(result, indent=1))
    if result["errors"]:
        typer.echo(
            f"{len(result['errors'])} rows have errors and were left out; fix them and re-run.", err=True
        )
        raise typer.Exit(1)


@eval_app.command("run")
def eval_run(
    name: Annotated[str, typer.Option(help="Results go to data/eval/results/<name>/")] = "baseline",
    config: RagConfigOpt = Path("config/rag.yaml"),
    split: Annotated[str, typer.Option(help="all | dev | test (deterministic 50/50 by item id)")] = "all",
) -> None:
    """Run BM25, dense and hybrid retrieval over every eval set."""
    from .evals.runner import render_summary, run_eval

    if split not in ("all", "dev", "test"):
        raise typer.BadParameter("split must be all, dev or test")
    summary = run_eval(_rag(config), name, split=split)
    typer.echo(render_summary(summary, name))


@eval_app.command("compare")
def eval_compare(
    baseline: Annotated[str, typer.Argument(help="Baseline run name")],
    candidate: Annotated[str, typer.Argument(help="Candidate run name")],
    config: RagConfigOpt = Path("config/rag.yaml"),
) -> None:
    """Paired bootstrap comparison of two runs; writes results/<candidate>/vs_<baseline>.md."""
    from .evals.compare import compare_runs, render_comparison

    cfg = _rag(config)
    cmp = compare_runs(cfg.eval_dir / "results", baseline, candidate, cfg.seed)
    md = render_comparison(cmp)
    (cfg.eval_dir / "results" / candidate / f"vs_{baseline}.md").write_text(md)
    typer.echo(md)


@eval_app.command("export-labels")
def eval_export_labels(
    out: Annotated[Path, typer.Argument(help="Output CSV")] = Path("reference/labels.csv"),
    config: RagConfigOpt = Path("config/rag.yaml"),
) -> None:
    """Write the sheet's labels (no question text; c<N> refs resolved) to a committable CSV."""
    import csv

    from .evals.labels import EXPORT_FIELDS, export_labels, read_sheet

    cfg = _rag(config)
    labels = export_labels(read_sheet(cfg.eval_dir / "label_sheet.csv"))
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=EXPORT_FIELDS)
        w.writeheader()
        w.writerows(labels)
    typer.echo(f"wrote {len(labels)} labelled rows to {out}")


@eval_app.command("sheet-from-labels")
def eval_sheet_from_labels(
    src: Annotated[
        Path, typer.Argument(help="Committed labels (CSV or JSONL) whose ids define the sheet")
    ] = Path("reference/labels.csv"),
    config: RagConfigOpt = Path("config/rag.yaml"),
) -> None:
    """Write <eval_dir>/label_sheet.csv with the rows for exactly the ids in `src`, rebuilt from
    eval_candidates.jsonl instead of re-sampled, so committed labels apply in a fresh clone.
    Each row keeps the stratum it was sampled in when `src` records it (export-labels does).

    Re-sampling (`build-sets`, `build-fresh-sheet`) depends on the whole candidate pool, so it
    can pick other questions than the ones that were labelled. A sheet that already has exactly
    these ids is kept; a sheet with other ids and labels on it is never overwritten (exit 1)."""
    from .evals.datasets import label_sheet_for_ids, write_label_sheet
    from .evals.labels import has_labels, read_sheet
    from .ingest.schema import read_jsonl

    cfg = _rag(config)
    labels = read_jsonl(src) if src.suffix == ".jsonl" else read_sheet(src)
    ids = [r["id"] for r in labels]
    sheet = cfg.eval_dir / "label_sheet.csv"
    if sheet.exists():
        existing = read_sheet(sheet)
        if {r["id"] for r in existing} == set(ids):
            typer.echo(json.dumps({"kept": str(sheet), "rows": len(existing)}))
            return
        if any(has_labels(r) for r in existing):
            typer.echo(f"{sheet} has labels for other ids; move it away first", err=True)
            raise typer.Exit(1)
    try:
        rows = label_sheet_for_ids(
            read_jsonl(cfg.corpus_dir / "eval_candidates.jsonl"),
            ids,
            {r["id"]: r["stratum"] for r in labels if r.get("stratum")},  # as sampled
        )
    except ValueError as e:
        typer.echo(str(e), err=True)
        raise typer.Exit(1) from e
    write_label_sheet(rows, sheet)
    typer.echo(json.dumps({"written": str(sheet), "rows": len(rows)}))


@eval_app.command("apply-labels")
def eval_apply_labels(
    src: Annotated[Path, typer.Argument(help="Labels as CSV (export-labels format) or JSONL")] = Path(
        "reference/labels.csv"
    ),
    labelled_by: Annotated[str | None, typer.Option(help="Override labelled_by for every row")] = None,
    config: RagConfigOpt = Path("config/rag.yaml"),
) -> None:
    """Merge labels into data/eval/label_sheet.csv by id (never overwrites differing labels)."""
    from .evals.labels import apply_labels, read_sheet, write_sheet
    from .ingest.schema import read_jsonl

    cfg = _rag(config)
    sheet = cfg.eval_dir / "label_sheet.csv"
    rows = read_sheet(sheet)
    labels = read_jsonl(src) if src.suffix == ".jsonl" else read_sheet(src)
    result = apply_labels(rows, labels, labelled_by)
    write_sheet(rows, sheet)
    typer.echo(json.dumps(result, indent=1))
    if result["conflicts"] or result["unknown_ids"]:
        raise typer.Exit(1)


@eval_app.command("revise-labels")
def eval_revise_labels(
    decisions: Annotated[Path, typer.Argument(help="JSON: {id: apply | keep | unsure} from the reviewer")],
    reviewer: Annotated[str, typer.Option(help="Who approved the fixes (recorded in notes)")],
    proposals: Annotated[Path, typer.Option(help="Proposed fixes")] = Path(
        "reference/label_fix_proposals.json"
    ),
    config: RagConfigOpt = Path("config/rag.yaml"),
) -> None:
    """Apply the label fixes a reviewer approved to data/eval/label_sheet.csv (overwrites the
    patched fields only). Then run export-labels and import-labels."""
    from .evals.labels import read_sheet, revise_labels, write_sheet

    cfg = _rag(config)
    sheet = cfg.eval_dir / "label_sheet.csv"
    rows = read_sheet(sheet)
    result = revise_labels(
        rows, json.loads(proposals.read_text()), json.loads(decisions.read_text()), reviewer
    )
    write_sheet(rows, sheet)
    typer.echo(json.dumps(result, indent=1))
    if result["unknown_ids"]:
        raise typer.Exit(1)


def _audit_rows(cfg, n: int, labeller: str, before: Path | None = None) -> list[dict[str, str]]:
    from .evals.labels import build_audit_sheet, overlay_labels, read_sheet
    from .ingest.schema import read_jsonl

    rows = read_sheet(cfg.eval_dir / "label_sheet.csv")
    if before is not None:  # the labels as they were when the audit ran
        overlay_labels(rows, read_sheet(before))
    titles = {d["metadata"]["path"]: d["title"] for d in read_jsonl(cfg.corpus_dir / "docs.jsonl")}
    for name in ("issues", "discussions", "release_notes"):
        titles |= {r["id"]: r["title"] for r in read_jsonl(cfg.corpus_dir / f"{name}.jsonl")}
    return build_audit_sheet(
        rows,
        {c["id"]: c for c in read_jsonl(cfg.corpus_dir / "eval_candidates.jsonl")},
        titles,
        n,
        cfg.seed,
        labeller,
    )


@eval_app.command("audit-sample")
def eval_audit_sample(
    n: Annotated[int, typer.Option(help="Rows to audit")] = 30,
    labeller: Annotated[str, typer.Option(help="Whose labels to audit (labelled_by)")] = "claude",
    before: Annotated[
        Path | None, typer.Option(help="Audit these labels (e.g. reference/labels_before_fixes.csv)")
    ] = None,
    config: RagConfigOpt = Path("config/rag.yaml"),
) -> None:
    """Write data/eval/audit_sheet.csv: a seeded sample of model labels for a human to check."""
    from .evals.judge import write_csv
    from .evals.labels import AUDIT_FIELDS, AUDIT_INPUTS, read_sheet

    cfg = _rag(config)
    path = cfg.eval_dir / "audit_sheet.csv"
    if path.exists() and any(any(r.get(c, "").strip() for c in AUDIT_INPUTS) for r in read_sheet(path)):
        raise typer.BadParameter(f"{path} already has reviewer answers; move it away first")
    rows = _audit_rows(cfg, n, labeller, before)
    write_csv(path, rows, AUDIT_FIELDS)
    typer.echo(f"wrote {len(rows)} rows to {path}")


@eval_app.command("audit-score")
def eval_audit_score(config: RagConfigOpt = Path("config/rag.yaml")) -> None:
    """Agreement between the reviewer and the model labels on the audit sheet."""
    from .evals.labels import read_sheet, score_audit

    cfg = _rag(config)
    result = score_audit(read_sheet(cfg.eval_dir / "audit_sheet.csv"), cfg.seed)
    (cfg.eval_dir / "audit_result.json").write_text(json.dumps(result, indent=1) + "\n")
    typer.echo(json.dumps(result, indent=1))


@eval_app.command("verify")
def eval_verify(
    name: Annotated[str, typer.Argument(help="Run to check, e.g. repro")],
    reference: Annotated[Path, typer.Option(help="Committed reference summary")] = Path(
        "reference/v4_summary.json"
    ),
    tol: Annotated[float, typer.Option(help="Max |difference| per metric mean")] = 0.01,
    config: RagConfigOpt = Path("config/rag.yaml"),
) -> None:
    """Check a run's numbers against the committed reference (exit 1 if any metric is off by > tol)."""
    from .evals.compare import verify_against_reference

    cfg = _rag(config)
    summary = json.loads((cfg.eval_dir / "results" / name / "summary.json").read_text())
    result = verify_against_reference(summary, json.loads(reference.read_text()), tol)
    typer.echo(json.dumps(result, indent=1))
    if not result["ok"]:
        raise typer.Exit(1)


# --------------------------------------------------------------------- Phase 3

OfflineLLMOpt = Annotated[
    bool, typer.Option("--offline-llm", help="Serve LLM calls from data/llm_cache only; a miss is an error.")
]


def _llm(cfg, offline: bool):
    from .llm import make_llm

    return make_llm(cfg.answer.llm, cfg.answer.cache_dir, offline)


@app.command()
def ask(
    question: Annotated[str, typer.Argument(help="A question about vLLM")],
    version: Annotated[
        str | None, typer.Option(help="Your vLLM version, e.g. 0.30.0 (default: detected in the question)")
    ] = None,
    config: RagConfigOpt = Path("config/rag.yaml"),
    offline_llm: OfflineLLMOpt = False,
    show_sources: Annotated[bool, typer.Option(help="Print every source, not only the cited ones")] = False,
) -> None:
    """Answer a vLLM question with cited sources (Phase 3)."""
    from .rag.answer import SourceRetriever, answer_question

    cfg = _rag(config)
    retriever = SourceRetriever(cfg)
    if cfg.answer.llm_rerank.enabled:
        from .llm import make_llm

        retriever.selector = make_llm(cfg.answer.llm_rerank.llm, cfg.answer.cache_dir, offline_llm)
    if cfg.answer.query_rewrite.enabled:
        from .llm import make_llm

        retriever.rewriter = make_llm(cfg.answer.query_rewrite.llm, cfg.answer.cache_dir, offline_llm)
    a = answer_question(retriever, _llm(cfg, offline_llm), question, version)
    typer.echo(f"\nAnswering for vLLM {a.version or '(version not stated)'} [{a.version_source}]\n")
    typer.echo(a.text + "\n")
    shown = a.sources if show_sources else a.cited_sources()
    if shown:
        typer.echo("Sources:")
        for s in shown:
            typer.echo(f"  [{s.n}] {s.title} - {s.url}")
    if a.invalid_citations:
        typer.echo(f"(cited sources that don't exist: {a.invalid_citations})", err=True)


@app.command()
def serve(
    host: Annotated[str, typer.Option(help="Address to bind (loopback by default)")] = "127.0.0.1",
    port: Annotated[int, typer.Option(help="Port (0 = any free port)")] = 8765,
    config: RagConfigOpt = Path("config/rag.yaml"),
    answer_config: Annotated[
        Path,
        typer.Option(help="Answer pipeline used when an LLM is available (default: the recommended ANS-10)"),
    ] = Path("config/experiments/answer_claude_bullets.yaml"),
    no_llm: Annotated[
        bool, typer.Option("--no-llm", help="Retrieval only, even if ANTHROPIC_API_KEY is set")
    ] = False,
    open_browser: Annotated[bool, typer.Option("--open", help="Open the page in the browser")] = False,
) -> None:
    """Local web UI: ask a question, see the sources, stream the answer (http://127.0.0.1:8765)."""
    from .web.app import serve as serve_web

    serve_web(config, answer_config, host, port, not no_llm, open_browser, echo=typer.echo)


@eval_app.command("answers")
def eval_answers(
    name: Annotated[str, typer.Option(help="Results go to data/eval/answers/<name>/")],
    config: RagConfigOpt = Path("config/rag.yaml"),
    limit: Annotated[
        int | None, typer.Option(help="First N labelled items (by id), for a quick check")
    ] = None,
    offline_llm: OfflineLLMOpt = False,
) -> None:
    """Answer every labelled question and score the answers (abstention, citations, versions)."""
    from .evals.answers import render_answer_summary, run_answer_eval

    cfg = _rag(config)
    llm = _llm(cfg, offline_llm)
    summary = run_answer_eval(cfg, llm, name, limit)
    typer.echo(render_answer_summary(summary))
    typer.echo(f"[llm-cache] {json.dumps(llm.stats)}")


@eval_app.command("compare-answers")
def eval_compare_answers(
    baseline: Annotated[str, typer.Argument(help="Baseline answer run")],
    candidate: Annotated[str, typer.Argument(help="Candidate answer run")],
    config: RagConfigOpt = Path("config/rag.yaml"),
) -> None:
    """Paired bootstrap comparison of two answer runs; writes answers/<candidate>/vs_<baseline>.md."""
    from .evals.answers import compare_answer_runs

    cfg = _rag(config)
    root = cfg.eval_dir / "answers"
    md = compare_answer_runs(root, baseline, candidate, cfg.seed)
    (root / candidate / f"vs_{baseline}.md").write_text(md)
    typer.echo(md)


@eval_app.command("judge")
def eval_judge(
    name: Annotated[str, typer.Argument(help="Answer run to judge (data/eval/answers/<name>/)")],
    config: RagConfigOpt = Path("config/rag.yaml"),
    offline_llm: OfflineLLMOpt = False,
) -> None:
    """Grade a run's answers against the gold answers with the LLM judge (adds judge_score)."""
    from .evals.judge import run_judge
    from .llm import make_llm

    cfg = _rag(config)
    llm = make_llm(cfg.judge.llm, cfg.answer.cache_dir, offline_llm)
    summary = run_judge(cfg, llm, name)
    typer.echo(json.dumps({"judge": summary["judge"], "judge_score": summary["results"].get("judge_score")}))
    typer.echo(f"[llm-cache] {json.dumps(llm.stats)}")
    if summary["judge"]["unparsed"]:
        # an unparsed verdict has no score and drops out of judge_score's mean, which would
        # bias it; fail so it gets looked at (judge.jsonl keeps the raw reply)
        typer.echo(f"{summary['judge']['unparsed']} verdicts didn't parse; see judge.jsonl", err=True)
        raise typer.Exit(1)


@eval_app.command("judge-sheet")
def eval_judge_sheet(
    name: Annotated[str, typer.Argument(help="Answer run to sample from")],
    n: Annotated[int, typer.Option(help="Rows to grade")] = 30,
    config: RagConfigOpt = Path("config/rag.yaml"),
) -> None:
    """Write answers/<name>/judge_sheet.csv: a seeded, blind sample of answers for a human to grade."""
    from .evals.judge import SHEET_FIELDS, build_judge_sheet, write_csv
    from .ingest.schema import read_jsonl

    cfg = _rag(config)
    run_dir = cfg.eval_dir / "answers" / name
    path = run_dir / "judge_sheet.csv"
    if path.exists():
        raise typer.BadParameter(f"{path} exists; it may hold grades. Move it away first.")
    items = {it["id"]: it for it in read_jsonl(cfg.eval_dir / "labelled.jsonl")}
    rows = build_judge_sheet(items, read_jsonl(run_dir / "per_item.jsonl"), n, cfg.seed)
    write_csv(path, rows, SHEET_FIELDS)
    typer.echo(f"wrote {len(rows)} rows to {path}; fill human_verdict with correct / partial / incorrect")


@eval_app.command("judge-agreement")
def eval_judge_agreement(
    name: Annotated[str, typer.Argument(help="Judged answer run whose sheet was graded")],
    sheet: Annotated[
        Path | None, typer.Option(help="Graded sheet (default: the run's judge_sheet.csv)")
    ] = None,
    config: RagConfigOpt = Path("config/rag.yaml"),
) -> None:
    """Human vs judge agreement (Cohen's kappa); the judge is trusted only above the preset bar."""
    from .evals.judge import judge_agreement, read_csv
    from .ingest.schema import read_jsonl

    cfg = _rag(config)
    run_dir = cfg.eval_dir / "answers" / name
    verdicts = {j["id"]: j["verdict"] for j in read_jsonl(run_dir / "judge.jsonl")}
    result = judge_agreement(read_csv(sheet or run_dir / "judge_sheet.csv"), verdicts, cfg.seed)
    (run_dir / "judge_agreement.json").write_text(json.dumps(result, indent=2) + "\n")
    typer.echo(json.dumps(result, indent=2))


@eval_app.command("export-llm-cache")
def eval_export_llm_cache(
    runs: Annotated[list[str], typer.Argument(help="Answer runs whose responses to export")],
    out: Annotated[Path, typer.Option(help="Gzipped JSONL to write")] = Path(
        "reference/llm_responses.jsonl.gz"
    ),
    config: RagConfigOpt = Path("config/rag.yaml"),
) -> None:
    """Export the cached LLM responses used by answer runs (responses only, no prompts)."""
    from .ingest.schema import read_jsonl
    from .llm.base import export_responses

    cfg = _rag(config)
    keys = set()
    for run in runs:
        rows = read_jsonl(cfg.eval_dir / "answers" / run / "per_item.jsonl")
        missing = [r["id"] for r in rows if not r["llm"].get("cache_key")]
        if missing:
            raise typer.BadParameter(
                f"{run}: {len(missing)} rows have no cache_key; re-run it with --offline-llm"
            )
        keys |= {r["llm"]["cache_key"] for r in rows}
        judge = cfg.eval_dir / "answers" / run / "judge.jsonl"
        if judge.exists():  # judge verdicts replay offline too
            keys |= {j["llm"]["cache_key"] for j in read_jsonl(judge) if j.get("llm")}
        keys |= {r["selection"]["cache_key"] for r in rows if r.get("selection")}  # source selection
        keys |= {r["rewrite"]["cache_key"] for r in rows if r.get("rewrite")}  # query rewrite
    for audit in (  # audits, ANS-9, label-fix adjudication
        "audit_llm.jsonl",
        "audit_llm_full.jsonl",
        "rewrite_retrieval.jsonl",
        "label_fix_adjudication.jsonl",
    ):
        if (cfg.eval_dir / audit).exists():
            keys |= {a["llm"]["cache_key"] for a in read_jsonl(cfg.eval_dir / audit)}
    n = export_responses(cfg.answer.cache_dir, out, keys)
    typer.echo(json.dumps({"runs": runs, "responses": n, "keys": len(keys), "out": str(out)}))
    if n != len(keys):
        raise typer.Exit(1)


@app.command("llm-spend")
def llm_spend(config: RagConfigOpt = Path("config/rag.yaml")) -> None:
    """Estimated Claude API spend recorded in the response cache, against the budget."""
    from .llm.base import BUDGET_USD, spend_by_model

    rows = spend_by_model(_rag(config).answer.cache_dir)
    total = sum(r["usd"] for r in rows.values())
    for model, r in sorted(rows.items()):
        if r["usd"]:
            typer.echo(f"{model:24} {int(r['calls']):5} calls  ${r['usd']:.2f}")
    typer.echo(f"total ${total:.2f} of ${BUDGET_USD:.0f} (VLLM_RAG_BUDGET_USD)")


@eval_app.command("import-llm-cache")
def eval_import_llm_cache(
    src: Annotated[Path, typer.Argument(help="Exported responses")] = Path(
        "reference/llm_responses.jsonl.gz"
    ),
    config: RagConfigOpt = Path("config/rag.yaml"),
) -> None:
    """Load exported LLM responses into data/llm_cache, so answer evals re-score with --offline-llm."""
    from .llm.base import import_responses

    typer.echo(json.dumps(import_responses(src, _rag(config).answer.cache_dir)))


@eval_app.command("audit-llm")
def eval_audit_llm(
    full: Annotated[bool, typer.Option(help="Audit every model-labelled row, not the sample")] = False,
    before: Annotated[
        Path | None, typer.Option(help="Audit these labels (e.g. reference/labels_before_fixes.csv)")
    ] = None,
    config: RagConfigOpt = Path("config/rag.yaml"),
    offline_llm: OfflineLLMOpt = False,
) -> None:
    """Model audit of the audit sample (not a human audit): writes audit_llm.csv and its score.

    --full audits every model-labelled row instead (audit_full_sheet.csv -> audit_llm_full.*)."""
    from .evals.audit_llm import run_audit_llm
    from .evals.judge import write_csv
    from .evals.labels import AUDIT_FIELDS
    from .llm import make_llm

    cfg = _rag(config)
    llm = make_llm(cfg.judge.audit_llm, cfg.answer.cache_dir, offline_llm)
    if full:
        write_csv(
            cfg.eval_dir / "audit_full_sheet.csv", _audit_rows(cfg, 10**9, "claude", before), AUDIT_FIELDS
        )
        result = run_audit_llm(cfg, llm, "audit_full_sheet.csv", "audit_llm_full")
    else:
        result = run_audit_llm(cfg, llm)
    typer.echo(json.dumps(result, indent=1))
    typer.echo(f"[llm-cache] {json.dumps(llm.stats)}")


@eval_app.command("adjudicate-fixes")
def eval_adjudicate_fixes(
    proposals: Annotated[Path, typer.Option(help="Proposed fixes")] = Path(
        "reference/label_fix_proposals.json"
    ),
    before: Annotated[Path, typer.Option(help="Labels the fixes were proposed against")] = Path(
        "reference/labels_before_fixes.csv"
    ),
    config: RagConfigOpt = Path("config/rag.yaml"),
    offline_llm: OfflineLLMOpt = False,
) -> None:
    """Blind model adjudication of the proposed label fixes (not a human decision): writes
    data/eval/label_fix_decisions.json for a reviewer to check before revise-labels."""
    from .evals.adjudicate import run_adjudication
    from .llm import make_llm

    cfg = _rag(config)
    llm = make_llm(cfg.judge.adjudicate_llm, cfg.answer.cache_dir, offline_llm)
    result = run_adjudication(cfg, llm, json.loads(proposals.read_text()), before)
    typer.echo(json.dumps(result, indent=1))
    typer.echo(f"[llm-cache] {json.dumps(llm.stats)}")
    if result["unparsed"]:
        raise typer.Exit(1)


@eval_app.command("rewrite-retrieval")
def eval_rewrite_retrieval(
    config: RagConfigOpt = Path("config/experiments/answer_claude_rewrite.yaml"),
    offline_llm: OfflineLLMOpt = False,
) -> None:
    """ANS-9 stage 1: does the query rewrite put gold into the selection pool more often?"""
    from .llm import make_llm
    from .rag.query_rewrite import rewrite_retrieval_check

    cfg = _rag(config)
    llm = make_llm(cfg.answer.query_rewrite.llm, cfg.answer.cache_dir, offline_llm)
    typer.echo(json.dumps(rewrite_retrieval_check(cfg, llm), indent=1))


@eval_app.command("verify-answers")
def eval_verify_answers(
    name: Annotated[str, typer.Argument(help="Answer run to check")],
    reference: Annotated[Path, typer.Option(help="Committed answer summary")] = Path(
        "reference/answers/ans_base_summary.json"
    ),
    tol: Annotated[float, typer.Option(help="Max |difference| per metric mean")] = 0.0,
    config: RagConfigOpt = Path("config/rag.yaml"),
) -> None:
    """Check an answer run's metrics against a committed reference (exit 1 on any difference > tol)."""
    from .evals.answers import verify_answer_summary

    cfg = _rag(config)
    summary = json.loads((cfg.eval_dir / "answers" / name / "summary.json").read_text())
    result = verify_answer_summary(summary, json.loads(reference.read_text()), tol)
    typer.echo(json.dumps(result, indent=1))
    if not result["ok"]:
        raise typer.Exit(1)


if __name__ == "__main__":
    app()


@lc_app.command("eval")
def lc_eval(
    name: Annotated[str, typer.Option(help="Results go to data/eval/results/<name>/")] = "langchain",
    against: Annotated[str, typer.Option(help="Recorded hand-built run to pair against")] = "v4_relabel",
    config: RagConfigOpt = Path("config/rag.yaml"),
    limit: Annotated[int, typer.Option(help="Only the first n items of each set (0 = all)")] = 0,
    reference: Annotated[bool, typer.Option(help="Also write reference/langchain_compare.{json,md}")] = False,
) -> None:
    """Build the Chroma store and BM25 retrievers, score them on the eval sets, compare."""
    from .lc.evals import render, run_lc_eval

    summary = run_lc_eval(_rag(config), name, against, limit or None)
    text = render(summary)
    if reference:
        Path("reference/langchain_compare.json").write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n")
        Path("reference/langchain_compare.md").write_text(text)
    typer.echo(text)


@lc_app.command("ask")
def lc_ask(
    question: str,
    model: Annotated[str, typer.Option(help="Claude model for the answer")] = "claude-haiku-5-5",
    config: RagConfigOpt = Path("config/rag.yaml"),
) -> None:
    """Answer one question with the LCEL chain (needs ANTHROPIC_API_KEY and `lc eval` run once)."""
    import numpy as np
    from langchain_anthropic import ChatAnthropic

    from .lc import chain as C
    from .lc import pipeline as P
    from .rag.indexes import ChunkStore

    cfg = _rag(config)
    store = ChunkStore.load(cfg.index_dir / "chunks.jsonl")
    docs = P.to_documents(store.chunks)
    vectors = np.load(cfg.index_dir / "dense" / "embeddings.npy")
    emb = P.ReusedEmbeddings(P.hf_embeddings(cfg.embedding), [c["text"] for c in store.chunks], vectors)
    chroma = P.build_chroma(cfg.index_dir / "chroma", docs, emb)
    chain = C.answer_chain(
        C.per_group_retriever(C.hybrid_retrievers(docs, chroma)), ChatAnthropic(model=model, max_tokens=1000)
    )
    out = chain.invoke(question)
    typer.echo(out["answer"] + "\n")
    for i, d in enumerate(out["sources"], 1):
        typer.echo(f"[{i}] {d.metadata['title']}  {d.metadata['url']}")
