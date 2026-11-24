"""MCP server: version-aware vLLM retrieval as tools for coding agents.

Any MCP client (Claude Code, Claude Desktop, Cursor, VS Code, Codex, Gemini CLI) can call
these tools. The client is already an LLM, so the default tools do no LLM calls of their own:
they return the evaluated Phase 3 retrieval (per-source BM25 lists, docs filtered to the
user's version, releases shown as their best-matching bullets) and let the agent answer.

Tools
- search_vllm: the 8 sources the answer layer would use (ANS-3 retrieval, ANS-10 release view).
- search_vllm_candidates: a deeper 40-candidate pool as short excerpts, for the agent to pick
  from. This is ANS-7/8's source selection with the agent as the selector; in the evals a
  model choosing from this pool raised gold-source recall from 0.53 to 0.64.
- read_vllm_source: the full record behind a source (thread + accepted answer, docs page,
  release notes).
- vllm_corpus_info: what the corpus covers (docs versions, releases, snapshot date).
- ask_vllm (only with --answer-config): the full answer pipeline with its own LLM. Off by
  default so the server never spends API budget unless asked.

Run: `uv run --extra mcp vllm-rag-mcp` (stdio). Register in Claude Code with
`claude mcp add vllm-rag -- uv run --directory <repo> --extra mcp vllm-rag-mcp`.
"""

from __future__ import annotations

import argparse
import json
import logging
import os
from functools import cached_property
from pathlib import Path
from typing import Any, Protocol

from .rag.answer import Source, format_source

log = logging.getLogger(__name__)

SERVER_INSTRUCTIONS = """Version-aware answers about vLLM (the LLM inference engine) from a pinned
corpus: vLLM docs at each covered release, every release's notes, and resolved GitHub issues
and answered discussions up to the corpus snapshot date (see vllm_corpus_info).

How to use:
1. Call search_vllm with the user's question (paste the error or issue text as-is) and their
   vLLM version if known. Each source states the versions it applies to and, for issues, the
   release that shipped the fix.
2. If those sources don't contain the resolution, call search_vllm_candidates and then
   read_vllm_source on the 1-3 most promising ids.
3. Answer for the user's version, cite source URLs, and recommend the release that fixes the
   problem when it is newer than theirs. If no source covers the problem, say so instead of
   guessing: the corpus stops at its snapshot date."""

MAX_QUESTION_CHARS = 6000
MAX_SOURCE_CHARS = 30000


class Retriever(Protocol):
    """The parts of rag.answer.SourceRetriever the tools use (a stub in tests)."""

    cfg: Any
    store: Any
    docs_versions: set[str]

    def resolve_version(self, query: str, version: str | None) -> tuple[str | None, str]: ...
    def sources(self, query: str, version: str | None, exclude: set[str] | None = None) -> list[Source]: ...
    def ranked_lists(
        self, query: str, version: str | None, exclude: set[str] | None = None, k: int | None = None
    ) -> dict[str, list[int]]: ...
    def fixed_in(self, record_id: str) -> list[str]: ...
    def text_of(self, i: int, query: str) -> str: ...


def _clip_question(q: str) -> str:
    q = q.strip()
    if not q:
        raise ValueError("question is empty")
    return q[:MAX_QUESTION_CHARS]


class VllmRagTools:
    """Tool logic, independent of the MCP transport so it can be unit-tested directly."""

    def __init__(self, retriever: Retriever, corpus_dir: Path) -> None:
        self.r = retriever
        self.corpus_dir = Path(corpus_dir)
        self._offsets: dict[str, tuple[str, int]] | None = None

    # -- version handling -------------------------------------------------------------------
    def _version_note(self, version: str | None, how: str) -> str:
        if version is None:
            return (
                "No vLLM version given or found in the question: docs from every covered "
                "version were searched. Ask the user for their version if it matters."
            )
        origin = {"flag": "given", "detected": "detected in the question"}.get(how, how)
        if version in self.r.docs_versions:
            return f"Answering for vLLM {version} ({origin}); docs filtered to {version}."
        covered = sorted(self.r.docs_versions, key=_vkey)
        span = f"{covered[0]}–{covered[-1]}" if covered else "none"
        return (
            f"Answering for vLLM {version} ({origin}). The corpus has docs for {span} only, so docs "
            f"from all covered versions were searched; release notes and issues cover every version."
        )

    # -- tools --------------------------------------------------------------------------------
    def search_sources(
        self, question: str, version: str | None = None, exclude: set[str] | None = None
    ) -> tuple[list[Source], str | None, str]:
        """The sources search() shows. `exclude` is the eval's leakage guard, not a tool argument."""
        q = _clip_question(question)
        resolved, how = self.r.resolve_version(q, version)
        return self.r.sources(q, resolved, exclude), resolved, how

    def search(self, question: str, version: str | None = None) -> str:
        sources, resolved, how = self.search_sources(question, version)
        head = self._version_note(resolved, how)
        if not sources:
            return head + "\n\nNo sources found."
        body = "\n\n---\n\n".join(_with_id(s) for s in sources)
        return f"{head}\n{len(sources)} sources, docs first, then threads, then release notes.\n\n{body}"

    def candidate_pool(
        self, question: str, version: str | None = None, exclude: set[str] | None = None
    ) -> tuple[list[int], str | None, str]:
        """Chunk indices of the deeper pool (one per record), in list order."""
        q = _clip_question(question)
        resolved, how = self.r.resolve_version(q, version)
        pool_cfg = self.r.cfg.answer.llm_rerank.pool
        lists = self.r.ranked_lists(q, resolved, exclude, k=max(pool_cfg.values()))
        picked, seen = [], set()
        for group, idxs in lists.items():
            for i in idxs[: pool_cfg.get(group, 10)]:
                rid = self.r.store.chunks[i]["record_id"]
                if rid not in seen:
                    seen.add(rid)
                    picked.append(i)
        return picked, resolved, how

    def candidates(self, question: str, version: str | None = None, snippet_chars: int = 600) -> str:
        from .evals.audit_llm import excerpt

        q = _clip_question(question)
        pool, resolved, how = self.candidate_pool(q, version)
        chunks = self.r.store.chunks
        blocks = []
        for i in pool:
            c = chunks[i]
            head = f"[{len(blocks) + 1}] id={c['record_id']} ({_kind(c['source_type'])}) {c['title']}"
            if c["source_type"] == "docs" and c.get("versions"):
                head += f" — docs for {_span(c['versions'])}"
            elif c["source_type"] == "release_notes" and c.get("versions"):
                head += f" — release v{c['versions'][0]}"
            fixed = self.r.fixed_in(c["record_id"])
            if fixed:
                head += f" — fix released in v{', v'.join(fixed)}"
            blocks.append(f"{head}\n{c['url']}\n{excerpt(self.r.text_of(i, q), q, snippet_chars)}")
        return (
            f"{self._version_note(resolved, how)}\n{len(blocks)} candidates with excerpts. Pick the ones "
            f"most likely to hold the resolution and read them with read_vllm_source(id).\n\n"
            + "\n\n".join(blocks)
        )

    def read(self, source_id: str, max_chars: int = 12000) -> str:
        rec = self._record(source_id.strip())
        if rec is None:
            raise ValueError(
                f"unknown source id {source_id!r}; use an id= value from search_vllm or "
                "search_vllm_candidates (e.g. issue:16583, release:v0.10.1)"
            )
        max_chars = max(500, min(int(max_chars), MAX_SOURCE_CHARS))
        md = rec.get("metadata", {})
        lines = [f"{_kind(rec['source_type'])}: {rec['title']}", f"URL: {rec['url']}"]
        if rec.get("versions"):
            lines.append(f"Versions: {_span(rec['versions'])}")
        if md.get("fixed_in"):
            lines.append(f"Fix released in: v{', v'.join(md['fixed_in'])}")
        if md.get("linked_prs"):
            lines.append(f"Linked PRs: {', '.join(f'#{p}' for p in md['linked_prs'][:10])}")
        text = rec.get("body") or ""
        answer = md.get("answer")
        if isinstance(answer, dict):
            answer = answer.get("body") or answer.get("text")
        if answer:
            text += f"\n\n## Accepted answer\n\n{answer}"
        if len(text) > max_chars:
            text = text[:max_chars] + f"\n\n[... truncated at {max_chars} of {len(text)} characters]"
        return "\n".join(lines) + "\n\n" + text

    def corpus_info(self) -> dict[str, Any]:
        manifest = json.loads((self.corpus_dir / "manifest.json").read_text())
        releases = sorted(
            {v for c in self.r.store.chunks if c["source_type"] == "release_notes" for v in c["versions"]},
            key=_vkey,
        )
        return {
            "repo": manifest.get("repo"),
            "snapshot_date": manifest.get("snapshot_date"),
            "docs_versions": sorted(self.r.docs_versions, key=_vkey),
            "release_notes": {
                "count": len(releases),
                "oldest": releases[0] if releases else None,
                "newest": releases[-1] if releases else None,
            },
            "records": {
                k: v.get("records") for k, v in manifest.get("files", {}).items() if k != "eval_candidates"
            },
            "note": "Anything after snapshot_date is not in the corpus.",
        }

    # -- record lookup --------------------------------------------------------------------------
    def _record(self, record_id: str) -> dict[str, Any] | None:
        if self._offsets is None:
            self._offsets = {}
            for name in ("docs", "issues", "discussions", "release_notes"):
                path = self.corpus_dir / f"{name}.jsonl"
                if not path.exists():
                    continue
                with path.open("rb") as f:
                    pos = f.tell()
                    for line in iter(f.readline, b""):
                        # ids are the first quoted "id" field; parse only the prefix we need
                        rid = _id_of(line)
                        if rid:
                            self._offsets[rid] = (name, pos)
                        pos = f.tell()
            # docs ids are per-content (docs:<path>@<hash>); also accept docs:<path>
            for rid, loc in list(self._offsets.items()):
                if rid.startswith("docs:") and "@" in rid:
                    self._offsets.setdefault(rid.split("@", 1)[0], loc)
        loc = self._offsets.get(record_id)
        if loc is None:
            return None
        name, pos = loc
        with (self.corpus_dir / f"{name}.jsonl").open("rb") as f:
            f.seek(pos)
            return json.loads(f.readline())


def _id_of(line: bytes) -> str | None:
    try:
        return json.loads(line)["id"]
    except (ValueError, KeyError):
        return None


def _vkey(v: str) -> tuple[int, ...]:
    from .ingest.versions import version_key

    return version_key(v)


def _span(versions: list[str]) -> str:
    vs = sorted(set(versions), key=_vkey)
    return vs[0] if len(vs) == 1 else f"{vs[0]}–{vs[-1]}"


def _kind(source_type: str) -> str:
    return {
        "docs": "docs",
        "issue": "GitHub issue",
        "discussion": "GitHub discussion",
        "release_notes": "release notes",
    }.get(source_type, source_type)


def _with_id(s: Source) -> str:
    text = format_source(s, versioned=True)
    first, _, rest = text.partition("\n")
    return f"{first}  (id={s.record_id})\n{rest}"


# -- MCP wiring ---------------------------------------------------------------------------------


class _LazyTools:
    """Loads the index on first use, so the server starts (and lists tools) instantly."""

    def __init__(
        self, config: Path, answer_config: Path | None, offline_llm: bool, release_bullets: int
    ) -> None:
        self.config, self.answer_config, self.offline_llm = config, answer_config, offline_llm
        self.release_bullets = release_bullets

    @cached_property
    def tools(self) -> VllmRagTools:
        import bm25s  # noqa: F401  (imported here so its logger can be quieted: it sets DEBUG on import)

        from .rag.answer import SourceRetriever
        from .rag.config import load_rag_config

        logging.getLogger("bm25s").setLevel(logging.WARNING)
        cfg = load_rag_config(self.config)
        if not (cfg.index_dir / "chunks.jsonl").exists():
            raise RuntimeError(
                f"no index at {cfg.index_dir}; build it first: `vllm-rag ingest all` then `vllm-rag index build`"
            )
        cfg.answer.llm_rerank.enabled = False  # the agent does source selection, not the server
        cfg.answer.query_rewrite.enabled = False
        cfg.answer.release_bullets = self.release_bullets
        return VllmRagTools(SourceRetriever(cfg), cfg.corpus_dir)

    @cached_property
    def answerer(self):
        from .llm import make_llm
        from .rag.answer import SourceRetriever
        from .rag.config import load_rag_config

        cfg = load_rag_config(self.answer_config)
        r = SourceRetriever(cfg)
        if cfg.answer.llm_rerank.enabled:
            r.selector = make_llm(cfg.answer.llm_rerank.llm, cfg.answer.cache_dir, self.offline_llm)
        if cfg.answer.query_rewrite.enabled:
            r.rewriter = make_llm(cfg.answer.query_rewrite.llm, cfg.answer.cache_dir, self.offline_llm)
        return r, make_llm(cfg.answer.llm, cfg.answer.cache_dir, self.offline_llm)


def build_server(
    config: Path, answer_config: Path | None = None, offline_llm: bool = False, release_bullets: int = 3
):
    from mcp.server.mcpserver import MCPServer
    from mcp.server.mcpserver.exceptions import ToolError
    from mcp.types import ToolAnnotations

    def call(fn, *args):
        # anticipated failures (bad id, empty question, missing index) reach the agent as text
        try:
            return fn(*args)
        except (ValueError, RuntimeError, FileNotFoundError) as e:
            raise ToolError(str(e)) from e

    lazy = _LazyTools(config, answer_config, offline_llm, release_bullets)
    server = MCPServer("vllm-rag", instructions=SERVER_INSTRUCTIONS, version="0.1.0")
    ro = ToolAnnotations(readOnlyHint=True, idempotentHint=True, openWorldHint=False)

    @server.tool(annotations=ro)
    def search_vllm(question: str, version: str | None = None) -> str:
        """Find vLLM docs, release notes and resolved GitHub issues relevant to a question or error.

        Args:
            question: The user's question or error/issue text (paste it as-is).
            version: The user's vLLM version, e.g. "0.30.0". Detected from the question when omitted.
        """
        return call(lambda: lazy.tools.search(question, version))

    @server.tool(annotations=ro)
    def search_vllm_candidates(question: str, version: str | None = None) -> str:
        """A deeper pool (~40) of candidate sources as short excerpts, for picking the best ones.

        Use when search_vllm's sources don't contain the resolution; then read the promising
        ones with read_vllm_source.

        Args:
            question: The user's question or error/issue text.
            version: The user's vLLM version, if known.
        """
        return call(lambda: lazy.tools.candidates(question, version))

    @server.tool(annotations=ro)
    def read_vllm_source(source_id: str, max_chars: int = 12000) -> str:
        """Read a whole source by its id (e.g. "issue:16583", "release:v0.10.1", "discussion:10033").

        Returns the full issue/discussion with its accepted answer and fix release, a whole
        release's notes, or a docs page.

        Args:
            source_id: An id= value from search_vllm or search_vllm_candidates.
            max_chars: Truncate the text to this many characters (500-30000).
        """
        return call(lambda: lazy.tools.read(source_id, max_chars))

    @server.tool(annotations=ro)
    def vllm_corpus_info() -> dict[str, Any]:
        """What the corpus covers: docs versions, release-notes range, record counts, snapshot date."""
        return call(lambda: lazy.tools.corpus_info())

    if answer_config is not None:

        @server.tool(annotations=ToolAnnotations(readOnlyHint=True, openWorldHint=True))
        def ask_vllm(question: str, version: str | None = None) -> str:
            """Answer a vLLM question with this project's own answer pipeline (uses its LLM; costs API calls).

            Args:
                question: The user's question or error/issue text.
                version: The user's vLLM version, if known.
            """
            from .rag.answer import answer_question

            retriever, llm = lazy.answerer
            a = answer_question(retriever, llm, _clip_question(question), version)
            cited = "\n".join(f"[{s.n}] {s.title} - {s.url}" for s in a.cited_sources())
            return (
                f"Answering for vLLM {a.version or '(version not stated)'}\n\n{a.text}\n\nSources:\n{cited}"
            )

    return server


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(prog="vllm-rag-mcp", description=__doc__.split("\n\n")[0])
    p.add_argument(
        "--config",
        type=Path,
        default=Path("config/rag.yaml"),
        help="Retrieval config (default config/rag.yaml)",
    )
    p.add_argument(
        "--release-bullets",
        type=int,
        default=3,
        help="Show each release as its N best-matching bullets (ANS-10); 0 = 128-token chunk",
    )
    p.add_argument(
        "--answer-config",
        type=Path,
        default=None,
        help="Enable the ask_vllm tool with this answer config (spends LLM calls)",
    )
    p.add_argument("--offline-llm", action="store_true", help="ask_vllm serves only cached LLM calls")
    p.add_argument("--transport", choices=["stdio", "streamable-http"], default="stdio")
    args = p.parse_args(argv)
    logging.basicConfig(level=logging.WARNING)  # stdout is the protocol channel; logs go to stderr
    for noisy in ("bm25s", "httpx", "sentence_transformers", "huggingface_hub"):
        logging.getLogger(noisy).setLevel(logging.WARNING)
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    server = build_server(args.config, args.answer_config, args.offline_llm, args.release_bullets)
    server.run(transport=args.transport)
