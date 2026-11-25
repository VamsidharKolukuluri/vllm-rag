"""The answer layer: retrieve per-source lists, number the sources, ask the LLM, parse the answer.

Retrieval is the Phase 2 default (docs/experiments.md, "Current state"): one ranked list per
source group (docs / threads / release notes), with docs restricted to the user's version when
the docs cover it. The best chunk of each of the top records in each list becomes a numbered
source, docs first.

Prompt variants (`answer.prompt`):
- versioned: the prompt states the version being answered for, every source carries the
  versions it applies to and the release that shipped its fix, and the model is told to
  recommend an upgrade when the fix is newer than the user's version.
- naive: the same sources and the same citation/abstention rules, without any of that.
The comparison between the two is a Phase 3 experiment (docs/experiments.md, ANS-2).
"""

from __future__ import annotations

import json
import re
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

from ..evals.labels import SOURCE_GROUPS
from ..evals.metrics import collapse_to_records
from ..ingest.versions import VersionDetector, version_key
from ..llm import LLM, LLMRequest
from ..llm.base import OnText
from .config import RagConfig
from .indexes import BM25Index, ChunkStore, DenseIndex, rrf
from .query import preprocess_query

ABSTAIN = "INSUFFICIENT_CONTEXT"
GROUP_LABEL = {
    "docs": "docs",
    "issue": "GitHub issue",
    "discussion": "GitHub discussion",
    "release_notes": "release notes",
}

_RULES = f"""Rules:
- Use only facts stated in the sources. Do not rely on outside knowledge of vLLM.
- Cite the sources that support each statement with their numbers in square brackets, e.g. [2] or [1][3].
- If the sources do not contain what is needed to answer, reply with the single line
  {ABSTAIN}: <one sentence on what is missing>
  and nothing else. Do not guess.
- Start with the direct answer. Keep it under 150 words. Include the exact flag, setting or
  command when the sources give one."""

SYSTEM_VERSIONED = f"""You answer questions about vLLM, the LLM inference and serving engine, using numbered sources:
docs pages, release notes and resolved GitHub issues and discussions.

{_RULES}
- Answers can depend on the vLLM version. Each source lists the versions it applies to, and
  issues list the release that shipped their fix. Prefer sources for the user's version.
- If a fix shipped in a release newer than the user's version, say which release has the fix
  and recommend upgrading to it. State the version your answer is for."""

# ANS-5: the versioned prompt plus a stricter standard for what counts as an answer
SYSTEM_STRICT = (
    SYSTEM_VERSIONED
    + f"""
- Before answering, check that a source addresses this exact problem, error or feature and
  says how it was resolved or how it works. Sources about a similar error, a different model
  or general setup are not enough: reply {ABSTAIN} instead of piecing an answer together."""
)

SYSTEM_NAIVE = f"""You answer questions about vLLM, the LLM inference and serving engine, using numbered sources:
docs pages, release notes and resolved GitHub issues and discussions.

{_RULES}"""


@dataclass
class Source:
    n: int
    record_id: str
    chunk_id: str
    source_type: str
    title: str
    url: str
    path: str | None
    versions: list[str]
    fixed_in: list[str]
    text: str
    score: float | None = None  # the retriever's score in its own per-source list (display only)


@dataclass
class Answer:
    question: str
    text: str
    abstained: bool
    citations: list[int]
    invalid_citations: list[int]
    sources: list[Source]
    version: str | None
    version_source: str  # flag | detected | none
    llm: dict[str, Any] = field(default_factory=dict)
    selection: dict[str, Any] | None = None  # answer.llm_rerank call, when enabled
    rewrite: dict[str, Any] | None = None  # answer.query_rewrite call, when enabled

    def cited_sources(self) -> list[Source]:
        by_n = {s.n: s for s in self.sources}
        return [by_n[n] for n in self.citations if n in by_n]


def _version_span(versions: list[str]) -> str:
    vs = sorted(set(versions), key=version_key)
    if not vs:
        return ""
    return vs[0] if len(vs) == 1 else f"{vs[0]}–{vs[-1]}"


def format_source(s: Source, versioned: bool) -> str:
    kind = GROUP_LABEL.get(s.source_type, s.source_type)
    lines = [f"[{s.n}] {kind}: {s.title}", f"URL: {s.url}"]
    if versioned:
        if s.source_type == "docs" and s.versions:
            lines.append(f"Docs for vLLM {_version_span(s.versions)}")
        elif s.source_type == "release_notes" and s.versions:
            lines.append(f"Release v{s.versions[0]}")
        elif s.source_type in ("issue", "discussion"):
            facts = []
            if s.versions:
                facts.append(f"reported on vLLM {', '.join(s.versions[:3])}")
            if s.fixed_in:
                facts.append(f"fix released in v{', v'.join(s.fixed_in)}")
            if facts:
                line = "; ".join(facts)
                lines.append(line[0].upper() + line[1:])
    return "\n".join(lines) + "\n\n" + s.text.strip()


def build_prompt(question: str, sources: list[Source], version: str | None, variant: str) -> tuple[str, str]:
    if variant not in ("versioned", "naive", "strict"):
        raise ValueError(f"unknown prompt variant {variant!r}")
    versioned = variant != "naive"
    system = {"versioned": SYSTEM_VERSIONED, "naive": SYSTEM_NAIVE, "strict": SYSTEM_STRICT}[variant]
    body = "\n\n---\n\n".join(format_source(s, versioned) for s in sources) or "(no sources found)"
    parts = [f"Sources:\n\n{body}", "---"]
    if versioned:
        parts.append(f"User's vLLM version: {version or 'not stated'}")
    parts.append(f"Question:\n{question.strip()}")
    return system, "\n\n".join(parts)


_CITE = re.compile(r"(?<!\w)\[(\d+(?:\s*[-–,]\s*\d+)*)\]")  # not code like x[0]


def parse_citations(text: str) -> list[int]:
    """Source numbers cited as [2], [1][3], [1, 3] or [1-3], in order of first appearance."""
    out: list[int] = []
    for m in _CITE.finditer(text):
        for part in re.split(r"\s*,\s*", m.group(1)):
            bounds = [int(x) for x in re.split(r"\s*[-–]\s*", part)]
            lo, hi = bounds[0], bounds[-1]
            for n in range(lo, hi + 1) if 0 <= hi - lo < 20 else (lo, hi):
                if n not in out:
                    out.append(n)
    return out


def is_abstention(text: str) -> bool:
    """The model declined: the marker starts some line (small models often explain first), or the
    answer is empty (e.g. a refusal)."""
    return not text.strip() or re.search(rf"(?m)^\W*{ABSTAIN}", text) is not None


class SourceRetriever:
    """Per-source-list retrieval with the docs version filter (the Phase 2 default setup)."""

    def __init__(self, cfg: RagConfig) -> None:
        self.cfg = cfg
        self.store = ChunkStore.load(cfg.index_dir / "chunks.jsonl")
        self.bm25 = BM25Index.load(cfg.index_dir / "bm25", self.store)
        self._dense: DenseIndex | None = None
        self.detector = VersionDetector({v for c in self.store.chunks for v in c["versions"]})
        self.docs_versions = {
            v for c in self.store.chunks if c["source_type"] == "docs" for v in c["versions"]
        }
        self._fixed_in: dict[str, list[str]] | None = None
        self.selector: LLM | None = None  # set to enable answer.llm_rerank
        self.last_selection: dict[str, Any] | None = None
        self.rewriter: LLM | None = None  # set to enable answer.query_rewrite
        self._release_view = None
        self.last_rewrite: dict[str, Any] | None = None
        self.last_scores: dict[int, float] = {}  # chunk index -> score from the last ranked_lists()

    @property
    def dense(self) -> DenseIndex:
        if self._dense is None:
            self._dense = DenseIndex.load(self.cfg.index_dir / "dense", self.store, self.cfg.embedding)
        return self._dense

    def fixed_in(self, record_id: str) -> list[str]:
        if self._fixed_in is None:
            self._fixed_in = {}
            for name in ("issues", "discussions"):
                path = self.cfg.corpus_dir / f"{name}.jsonl"
                if path.exists():
                    with path.open() as f:
                        for line in f:
                            rec = json.loads(line)
                            if rec["metadata"].get("fixed_in"):
                                self._fixed_in[rec["id"]] = rec["metadata"]["fixed_in"]
        return self._fixed_in.get(record_id, [])

    def resolve_version(self, query: str, version: str | None) -> tuple[str | None, str]:
        if version:
            return version.removeprefix("v"), "flag"
        found = self.detector.detect(preprocess_query(query, self.cfg.retrieval.query_mode))
        return (found[0].version, "detected") if found else (None, "none")

    def ranked_lists(
        self,
        query: str,
        version: str | None,
        exclude: set[str] | None = None,
        k: int | None = None,
        extra: str = "",
    ) -> dict[str, list[int]]:
        """group -> chunk indices of the top-k distinct records (k defaults to retrieval.k).
        `extra` is appended to the cleaned query (the ANS-9 rewrite)."""
        r = self.cfg.retrieval
        q = preprocess_query(query, r.query_mode)
        if extra:
            q = f"{q}\n{extra}"
        filter_version = version if version in self.docs_versions else None
        exclude = exclude or set()
        kind = self.cfg.answer.retriever
        qvec = self.dense.encode_queries([q])[0] if kind in ("dense", "hybrid") else None
        out = {}
        self.last_scores = {}
        for group, sources in SOURCE_GROUPS.items():
            mask = self.store.mask(sources, filter_version)
            if kind == "bm25":
                hits = self.bm25.search(q, r.candidates, exclude, r.candidates, mask)
            elif kind == "dense":
                hits = self.dense.search_vector(qvec, r.candidates, exclude, r.candidates, mask)
            elif kind == "hybrid":
                lex = self.bm25.search(q, r.candidates, exclude, r.candidates, mask)
                sem = self.dense.search_vector(qvec, r.candidates, exclude, r.candidates, mask)
                hits = rrf([lex, sem], r.candidates, r.rrf_k, r.fusion_weights)
            else:
                raise ValueError(f"unknown answer.retriever {kind!r}")
            self.last_scores.update(hits)
            out[group] = collapse_to_records([i for i, _ in hits], self.store.chunks, k or r.k)
        return out

    def text_of(self, i: int, query: str) -> str:
        """What a source shows: its chunk, or for a release with answer.release_bullets set,
        the release's best-matching bullets (ANS-10)."""
        c = self.store.chunks[i]
        n = self.cfg.answer.release_bullets
        if n and c["source_type"] == "release_notes":
            if self._release_view is None:
                from .release_view import ReleaseBullets

                self._release_view = ReleaseBullets(self.cfg.corpus_dir)
            view = self._release_view.view(
                c["record_id"], preprocess_query(query, self.cfg.retrieval.query_mode), n
            )
            if view:
                return view
        return c["text"]

    def _group(self, i: int) -> str:
        st = self.store.chunks[i]["source_type"]
        return next((g for g, types in SOURCE_GROUPS.items() if st in types), "other")

    def _take(self, lists: dict[str, list[int]], per_list: dict[str, int]) -> list[int]:
        picked: list[int] = []
        for group, n in per_list.items():
            taken: list[int] = []
            pages: set[str] = set()
            for i in lists.get(group, []):
                # each docs version is its own record, so without a version filter one page can
                # fill every docs slot; dedupe keeps its best-ranked version only
                page = self.store.chunks[i].get("path")
                if self.cfg.answer.dedupe_docs_pages and page:
                    if page in pages:
                        continue
                    pages.add(page)
                taken.append(i)
                if len(taken) == n:
                    break
            picked += taken
        return picked

    def sources(self, query: str, version: str | None, exclude: set[str] | None = None) -> list[Source]:
        rr = self.cfg.answer.llm_rerank
        per_list = self.cfg.answer.sources_per_list
        self.last_selection = self.last_rewrite = None
        extra = ""
        if self.cfg.answer.query_rewrite.enabled and self.rewriter is not None:
            from .query_rewrite import rewrite_query

            extra, self.last_rewrite = rewrite_query(
                query, self.rewriter, self.cfg.answer.query_rewrite.llm.max_tokens
            )
        if rr.enabled and self.selector is not None:
            from .source_select import select_sources

            depth = max([*rr.pool.values(), *per_list.values()])
            lists = self.ranked_lists(query, version, exclude, k=depth, extra=extra)
            default = self._take(lists, per_list)
            pool = self._take(lists, rr.pool)
            chosen, self.last_selection = select_sources(
                query,
                version,
                pool,
                self.store.chunks,
                self.fixed_in,
                self.selector,
                rr.llm.max_tokens,
                rr.snippet_chars,
                text_of=lambda i: self.text_of(i, query),
            )
            # same context size as the default: top up from the default picks
            budget = sum(per_list.values())
            picked = chosen[:budget]
            picked += [i for i in default if i not in picked][: budget - len(picked)]
            order = {"docs": 0, "threads": 1, "release_notes": 2}
            picked.sort(key=lambda i: order.get(self._group(i), 3))  # keep docs-first numbering
        else:
            # retrieval.k records per list can hold fewer distinct docs pages than the docs slots
            # (one record per docs version), so the default can end up with 7 sources, not 8
            k = max([*rr.pool.values(), *per_list.values()]) if self.cfg.answer.fill_from_pool_depth else None
            picked = self._take(self.ranked_lists(query, version, exclude, k=k, extra=extra), per_list)
        out = []
        for n, i in enumerate(picked, start=1):
            c = self.store.chunks[i]
            out.append(
                Source(
                    n=n,
                    record_id=c["record_id"],
                    chunk_id=c["chunk_id"],
                    source_type=c["source_type"],
                    title=c["title"],
                    url=c["url"],
                    path=c.get("path"),
                    versions=c["versions"],
                    fixed_in=self.fixed_in(c["record_id"]),
                    text=self.text_of(i, query),
                    score=self.last_scores.get(i),
                )
            )
        return out


def answer_question(
    retriever: SourceRetriever,
    llm: LLM,
    question: str,
    version: str | None = None,
    exclude: set[str] | None = None,
    on_sources: Callable[[list[Source], str | None, str], None] | None = None,
    on_text: OnText | None = None,
) -> Answer:
    """`on_sources(sources, version, how)` is called once the sources are fixed, before the answer
    call; `on_text` streams the answer's text deltas (see llm.base.OnText). Both are for the web UI."""
    cfg = retriever.cfg.answer
    resolved, how = retriever.resolve_version(question, version)
    sources = retriever.sources(question, resolved, exclude)
    if on_sources is not None:
        on_sources(sources, resolved, how)
    system, user = build_prompt(question, sources, resolved, cfg.prompt)
    req = LLMRequest(system=system, user=user, max_tokens=cfg.llm.max_tokens)
    resp = llm.complete(req, on_text=on_text) if on_text is not None else llm.complete(req)
    abstained = is_abstention(resp.text)
    cites = [] if abstained else parse_citations(resp.text)
    valid = {s.n for s in sources}
    return Answer(
        question=question,
        text=resp.text,
        abstained=abstained,
        citations=[n for n in cites if n in valid],
        invalid_citations=[n for n in cites if n not in valid],
        sources=sources,
        version=resolved,
        version_source=how,
        llm={
            **llm.identity(),
            "stop_reason": resp.stop_reason,
            "usage": resp.usage,
            "seconds": resp.seconds,
            "cached": resp.cached,
            "cache_key": llm.key(req) if hasattr(llm, "key") else None,
        },
        selection=retriever.last_selection,
        rewrite=retriever.last_rewrite,
    )
