"""MCP server tools against a stub retriever and a tiny corpus (no index, no network)."""

from __future__ import annotations

import asyncio
import json
from types import SimpleNamespace

import pytest

from vllm_rag.mcp_server import VllmRagTools
from vllm_rag.rag.answer import Source

CHUNKS = [
    {
        "record_id": "docs:serving.md@aaa",
        "source_type": "docs",
        "title": "Serving",
        "url": "https://docs.vllm.ai/en/v0.30.0/serving/",
        "versions": ["0.29.0", "0.30.0"],
        "text": "Use --gpu-memory-utilization to cap memory. Default 0.92.",
    },
    {
        "record_id": "issue:100",
        "source_type": "issue",
        "title": "OOM on start",
        "url": "https://github.com/vllm-project/vllm/issues/100",
        "versions": ["0.29.0"],
        "text": "OOM at startup. Fixed by lowering gpu memory utilization.",
    },
    {
        "record_id": "release:v0.31.0",
        "source_type": "release_notes",
        "title": "vLLM v0.31.0",
        "url": "https://github.com/vllm-project/vllm/releases/tag/v0.31.0",
        "versions": ["0.31.0"],
        "text": "* [Bugfix] fix OOM at startup (#123)",
    },
]


class StubRetriever:
    def __init__(self) -> None:
        self.cfg = SimpleNamespace(
            answer=SimpleNamespace(
                llm_rerank=SimpleNamespace(pool={"docs": 2, "threads": 2, "release_notes": 2})
            )
        )
        self.store = SimpleNamespace(chunks=CHUNKS)
        self.docs_versions = {"0.29.0", "0.30.0"}
        self.calls: list[tuple] = []

    def resolve_version(self, query, version):
        return (version.removeprefix("v"), "flag") if version else (None, "none")

    def sources(self, query, version, exclude=None):
        self.calls.append(("sources", version, frozenset(exclude or ())))
        out = []
        for n, c in enumerate(c for c in CHUNKS if c["record_id"] not in (exclude or set())):
            out.append(
                Source(
                    n=n + 1,
                    record_id=c["record_id"],
                    chunk_id=c["record_id"] + "#0",
                    source_type=c["source_type"],
                    title=c["title"],
                    url=c["url"],
                    path=None,
                    versions=c["versions"],
                    fixed_in=self.fixed_in(c["record_id"]),
                    text=c["text"],
                )
            )
        return out

    def ranked_lists(self, query, version, exclude=None, k=None):
        self.calls.append(("ranked", version, k))
        return {"docs": [0, 0], "threads": [1], "release_notes": [2]}  # duplicate record collapses

    def fixed_in(self, record_id):
        return ["0.31.0"] if record_id == "issue:100" else []

    def text_of(self, i, query):
        return CHUNKS[i]["text"]


@pytest.fixture
def corpus(tmp_path):
    (tmp_path / "manifest.json").write_text(
        json.dumps(
            {
                "repo": "vllm-project/vllm",
                "snapshot_date": "2026-11-10T00:00:00Z",
                "files": {"issues": {"records": 1}, "eval_candidates": {"records": 9}},
            }
        )
    )
    issue = {
        "id": "issue:100",
        "source_type": "issue",
        "title": "OOM on start",
        "url": "https://github.com/vllm-project/vllm/issues/100",
        "versions": ["0.29.0"],
        "body": "x" * 800,
        "metadata": {"fixed_in": ["0.31.0"], "answer": "Lower it.", "linked_prs": [123]},
    }
    doc = {
        "id": "docs:serving.md@aaa",
        "source_type": "docs",
        "title": "Serving",
        "url": "https://docs.vllm.ai/",
        "versions": ["0.30.0"],
        "body": "page",
        "metadata": {},
    }
    (tmp_path / "issues.jsonl").write_text(json.dumps(issue) + "\n")
    (tmp_path / "docs.jsonl").write_text(json.dumps(doc) + "\n")
    return tmp_path


def test_search_shows_ids_versions_and_fix_release(corpus):
    tools = VllmRagTools(StubRetriever(), corpus)
    out = tools.search("OOM at startup", "v0.30.0")
    assert out.startswith("Answering for vLLM 0.30.0 (given); docs filtered to 0.30.0.")
    assert "(id=issue:100)" in out and "Reported on vLLM 0.29.0; fix released in v0.31.0" in out
    assert "Docs for vLLM 0.29.0–0.30.0" in out


def test_version_outside_docs_coverage_is_explained(corpus):
    out = VllmRagTools(StubRetriever(), corpus).search("OOM", "0.8.5")
    assert "docs for 0.29.0–0.30.0 only" in out


def test_exclude_reaches_the_retriever(corpus):
    r = StubRetriever()
    sources, _, _ = VllmRagTools(r, corpus).search_sources("q", None, {"issue:100"})
    assert [s.record_id for s in sources] == ["docs:serving.md@aaa", "release:v0.31.0"]
    assert r.calls[-1] == ("sources", None, frozenset({"issue:100"}))


def test_candidates_one_per_record_with_ids(corpus):
    r = StubRetriever()
    out = VllmRagTools(r, corpus).candidates("gpu memory utilization")
    assert "3 candidates" in out and out.count(" id=") == 3
    assert "fix released in v0.31.0" in out and "release v0.31.0" in out
    assert ("ranked", None, 2) in r.calls  # pool depth = max per-list pool size


def test_read_full_record_and_docs_alias(corpus):
    tools = VllmRagTools(StubRetriever(), corpus)
    out = tools.read("issue:100")
    assert "Fix released in: v0.31.0" in out and "## Accepted answer\n\nLower it." in out
    assert "Linked PRs: #123" in out
    assert tools.read("docs:serving.md").endswith("page")  # id without the content hash
    assert "truncated at 500" in tools.read("issue:100", max_chars=10)  # clamped to the minimum


def test_errors_are_helpful(corpus):
    tools = VllmRagTools(StubRetriever(), corpus)
    with pytest.raises(ValueError, match="unknown source id"):
        tools.read("issue:999")
    with pytest.raises(ValueError, match="empty"):
        tools.search("   ")


def test_corpus_info(corpus):
    info = VllmRagTools(StubRetriever(), corpus).corpus_info()
    assert info["docs_versions"] == ["0.29.0", "0.30.0"]
    assert info["release_notes"] == {"count": 1, "oldest": "0.31.0", "newest": "0.31.0"}
    assert info["records"] == {"issues": 1}


def test_over_mcp_protocol(corpus, monkeypatch):
    mcp = pytest.importorskip("mcp")
    from vllm_rag import mcp_server

    monkeypatch.setattr(mcp_server._LazyTools, "tools", VllmRagTools(StubRetriever(), corpus))
    server = mcp_server.build_server(corpus / "unused.yaml")

    async def run():
        async with mcp.Client(server) as c:
            names = sorted(t.name for t in (await c.list_tools()).tools)
            ok = await c.call_tool("search_vllm", {"question": "OOM", "version": "0.30.0"})
            bad = await c.call_tool("read_vllm_source", {"source_id": "issue:999"})
            return names, ok, bad

    names, ok, bad = asyncio.run(run())
    assert names == ["read_vllm_source", "search_vllm", "search_vllm_candidates", "vllm_corpus_info"]
    assert not ok.is_error and "(id=issue:100)" in ok.content[0].text
    assert bad.is_error and "unknown source id" in bad.content[0].text
