"""End-to-end eval runner on a tiny index, with a hashed bag-of-words encoder instead of bge."""

import json
import zlib

import numpy as np

from vllm_rag.ingest.schema import write_jsonl
from vllm_rag.rag.config import (
    ChunkingConfig,
    EmbeddingConfig,
    EvalsConfig,
    EvalSetConfig,
    RagConfig,
    RetrievalConfig,
)
from vllm_rag.rag.indexes import BM25Index, ChunkStore, DenseIndex


def fake_encode(self, texts, progress=False):
    out = np.zeros((len(texts), 64), dtype=np.float32)
    for i, t in enumerate(texts):
        for w in t.lower().replace("`", " ").split():
            out[i, zlib.crc32(w.encode()) % 64] += 1
    return out / np.maximum(np.linalg.norm(out, axis=1, keepdims=True), 1e-9)


CHUNKS = [
    {
        "chunk_id": "docs:ea@30#000",
        "record_id": "docs:ea@30",
        "path": "docs/configuration/engine_args.md",
        "text": "Engine Arguments --max-num-seqs default 256",
        "versions": ["0.30.0"],
    },
    {
        "chunk_id": "docs:ea@31#000",
        "record_id": "docs:ea@31",
        "path": "docs/configuration/engine_args.md",
        "text": "Engine Arguments --max-num-seqs default 1024",
        "versions": ["0.31.0"],
    },
    {
        "chunk_id": "issue:9#000",
        "record_id": "issue:9",
        "path": None,
        "text": "How do I set the max-num-seqs default? It is the question itself",
        "versions": [],
    },
    {
        "chunk_id": "docs:lora#000",
        "record_id": "docs:lora",
        "path": "docs/features/lora.md",
        "text": "LoRA adapters serving with enable-lora",
        "versions": ["0.31.0"],
    },
]


def typed_chunks():
    return [{**c, "source_type": s} for c, s in zip(CHUNKS, ["docs", "docs", "issue", "docs"], strict=True)]


def test_run_eval_end_to_end(tmp_path, monkeypatch):
    monkeypatch.setattr(DenseIndex, "_encode", fake_encode)
    cfg = RagConfig(
        corpus_dir=tmp_path / "corpus",
        index_dir=tmp_path / "index",
        eval_dir=tmp_path / "eval",
        chunking=ChunkingConfig(),
        embedding=EmbeddingConfig(model="fake", revision="0"),
        retrieval=RetrievalConfig(k=10, candidates=10),
        evals=EvalsConfig(sets={"docs_link": EvalSetConfig()}),
    )
    write_jsonl(cfg.index_dir / "chunks.jsonl", typed_chunks(), sort_key="chunk_id")
    store = ChunkStore.load(cfg.index_dir / "chunks.jsonl")
    BM25Index(store).build().save(cfg.index_dir / "bm25")
    emb_sha = DenseIndex(store, cfg.embedding).build().save(cfg.index_dir / "dense")
    (cfg.index_dir / "manifest.json").write_text(
        json.dumps(
            {
                "chunks": {"sha256": "x"},
                "corpus_files_sha256": {},
                "dense": {"model": "fake", "revision": "0", "embeddings_sha256": emb_sha},
            }
        )
    )
    write_jsonl(
        cfg.eval_dir / "engine_args_version.jsonl",
        [
            {
                "id": "q1",
                "set": "engine_args_version",
                "query": "default of --max-num-seqs in vLLM 0.30.0",
                "gold": {"records": ["docs:ea@30"], "paths": []},
                "exclude": [],
            }
        ],
    )
    write_jsonl(
        cfg.eval_dir / "docs_link.jsonl",
        [
            {
                "id": "q2",
                "set": "docs_link",
                "query": "How do I set the max-num-seqs default?",
                "gold": {"records": [], "paths": ["docs/configuration/engine_args.md"]},
                "exclude": ["issue:9"],
            }
        ],
    )

    write_jsonl(
        cfg.eval_dir / "labelled.jsonl",
        [
            {
                "id": "h1",
                "set": "labelled",
                "query": "serving LoRA adapters",
                "gold": {"records": ["issue:9"], "paths": ["docs/features/lora.md"]},
                "exclude": [],
            },
            {
                "id": "h2",
                "set": "labelled",
                "query": "x",
                "gold": {"records": [], "paths": []},
                "exclude": [],
            },
        ],
    )

    from vllm_rag.evals.runner import run_eval

    summary = run_eval(cfg, "t")
    rows = [json.loads(line) for line in (cfg.eval_dir / "results/t/per_item.jsonl").read_text().splitlines()]
    # the question's own issue never appears in its results
    assert all("issue:9" not in r["top_records"] for r in rows if r["item"] == "q2")
    res = summary["sets"]["docs_link"]["results"]
    assert res["bm25|mixed"]["recall@1"]["mean"] == 1.0
    assert "delta_vs_mixed" in res["bm25|per_source"] and "delta_vs_mixed" not in res["bm25|mixed"]
    ea = summary["sets"]["engine_args_version"]
    assert ea["queries_with_detected_version"] == 1
    # with the version named in the query, the 0.31.0 page can't outrank 0.30.0
    v = [r for r in rows if r["item"] == "q1" and r["variant"] == "per_source+version"]
    assert all("docs:ea@31" not in r["top_records"] for r in v)
    assert all(r["metrics"]["recall@1"] == 1.0 and r["metrics"]["wrong_version@1"] == 0.0 for r in v)
    # routed = the configured retriever per list: dense for docs lists, hybrid in `mixed`
    by = {(r["item"], r["retriever"], r["variant"]): r["top_records"] for r in rows}
    assert by[("q2", "routed", "per_source")] == by[("q2", "dense", "per_source")]
    assert by[("q2", "routed", "mixed")] == by[("q2", "hybrid", "mixed")]
    hl = summary["sets"]["labelled"]
    assert hl["n"] == 1 and hl["n_without_gold"] == 1  # unanswerable items aren't retrieval-scored
    assert hl["results"]["bm25|per_source"]["recall@1"]["mean"] == 1.0
    # per_source on `labelled` searches all three lists (never chosen from the gold) and takes the best rank
    h1 = [r for r in rows if r["item"] == "h1" and r["variant"] == "per_source"]
    assert all(set(r["top_records"]) <= {"docs:ea@30", "docs:ea@31", "docs:lora", "issue:9"} for r in h1)
    assert set(summary["sets"]) == {
        "docs_link",
        "engine_args_version",
        "labelled",
    }  # missing files skipped
    assert "| hybrid | per_source+version |" in (cfg.eval_dir / "results/t/summary.md").read_text()


def test_chunk_store_masks():
    store = ChunkStore(typed_chunks())
    assert store.mask() is None
    assert store.mask(frozenset({"docs"})).tolist() == [True, True, False, True]
    # version filter applies to docs only; other sources pass through
    assert store.mask(None, "0.30.0").tolist() == [True, False, True, False]
    assert store.mask(frozenset({"docs"}), "0.30.0").tolist() == [True, False, False, False]


def test_reranker_reorders_head_only(monkeypatch):
    from vllm_rag.rag.config import RerankConfig
    from vllm_rag.rag.rerank import Reranker

    class FakeCE:
        def predict(self, pairs, **kw):
            return [float("lora" in text.lower()) for _, text in pairs]

    r = Reranker.__new__(Reranker)
    r.cfg, r.model = RerankConfig(model="m", revision="r", top_n=3), FakeCE()
    store = ChunkStore(typed_chunks())
    hits = [(0, 0.9), (1, 0.8), (3, 0.7), (2, 0.6)]
    out = r.rerank("q", hits, store)
    assert [i for i, _ in out] == [3, 0, 1, 2]  # lora chunk promoted; tail (chunk 2) untouched
