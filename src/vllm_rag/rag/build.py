"""Build chunks + BM25 + dense indexes, with a manifest tying them to their inputs.

Each stage is skipped when its inputs are unchanged (same corpus files, same config section,
same pinned model), so re-running `vllm-rag index build` is cheap.
"""

from __future__ import annotations

import hashlib
import json
import logging
import time
from pathlib import Path
from typing import Any

from ..ingest.schema import dumps, read_jsonl, write_jsonl
from .chunking import chunk_record, hf_token_counter
from .config import RagConfig
from .indexes import BM25Index, ChunkStore, DenseIndex, EmbeddingCache, resolve_device

log = logging.getLogger(__name__)

SOURCES = ("docs", "release_notes", "issues", "discussions")


def _sha(obj: Any) -> str:
    return hashlib.sha256(dumps(obj).encode()).hexdigest()


def corpus_fingerprint(corpus_dir: Path) -> dict[str, str]:
    manifest = json.loads((corpus_dir / "manifest.json").read_text())
    return {name: manifest["files"][name]["sha256"] for name in SOURCES if name in manifest["files"]}


def build_index(cfg: RagConfig, stages: tuple[str, ...] = ("chunks", "bm25", "dense")) -> dict[str, Any]:
    out = cfg.index_dir
    out.mkdir(parents=True, exist_ok=True)
    mpath = out / "manifest.json"
    manifest = json.loads(mpath.read_text()) if mpath.exists() else {}
    corpus = corpus_fingerprint(cfg.corpus_dir)
    tok_key = {"model": cfg.embedding.model, "revision": cfg.embedding.revision}

    chunk_key = _sha({"corpus": corpus, "chunking": cfg.chunking.model_dump(), "tokenizer": tok_key})
    chunks_file = out / "chunks.jsonl"
    if "chunks" in stages and (
        manifest.get("chunks", {}).get("key") != chunk_key or not chunks_file.exists()
    ):
        t = time.time()
        ntok = hf_token_counter(cfg.embedding.model, cfg.embedding.revision)
        chunks = []
        for name in SOURCES:
            for rec in read_jsonl(cfg.corpus_dir / f"{name}.jsonl"):
                chunks += [c.to_dict() for c in chunk_record(rec, cfg.chunking, ntok)]
        write_jsonl(chunks_file, chunks, sort_key="chunk_id")
        manifest["chunks"] = {
            "key": chunk_key,
            "count": len(chunks),
            "sha256": hashlib.sha256(chunks_file.read_bytes()).hexdigest(),
            "by_source": _count(chunks, "source_type"),
            "by_kind": _count(chunks, "kind"),
            "max_tokens_observed": max(c["n_tokens"] for c in chunks),
        }
        manifest.pop("bm25", None)
        manifest.pop("dense", None)
        log.info("chunked corpus into %d chunks in %.0fs", len(chunks), time.time() - t)
    store = ChunkStore.load(chunks_file)
    chunks_sha = manifest["chunks"]["sha256"]

    if "bm25" in stages and manifest.get("bm25", {}).get("chunks_sha256") != chunks_sha:
        t = time.time()
        BM25Index(store).build().save(out / "bm25")
        manifest["bm25"] = {"chunks_sha256": chunks_sha, "tokenizer": "bm25s en-stopwords + snowball english"}
        log.info("bm25 built in %.0fs", time.time() - t)

    dense_key = _sha(
        {"chunks": chunks_sha, "embedding": cfg.embedding.model_dump(exclude={"batch_size", "device"})}
    )
    if "dense" in stages and manifest.get("dense", {}).get("key") != dense_key:
        t = time.time()
        cache = EmbeddingCache(
            cfg.embedding_cache_dir / f"{cfg.embedding.model.replace('/', '__')}@{cfg.embedding.revision}"
        )
        dense = DenseIndex(store, cfg.embedding).build(cache)
        emb_sha = dense.save(out / "dense")
        manifest["dense"] = {
            "key": dense_key,
            "model": cfg.embedding.model,
            "revision": cfg.embedding.revision,
            "dim": int(dense.embeddings.shape[1]),
            "device": resolve_device(cfg.embedding.device),
            # float results can differ in the last bits across devices; recorded, not asserted
            "embeddings_sha256": emb_sha,
            "seconds": round(time.time() - t),
        }
        log.info("dense built in %.0fs", time.time() - t)

    manifest["rag_config_sha256"] = cfg.config_sha256
    manifest["corpus_files_sha256"] = corpus
    mpath.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n")
    return manifest


def _count(rows: list[dict], key: str) -> dict[str, int]:
    out: dict[str, int] = {}
    for r in rows:
        out[r[key]] = out.get(r[key], 0) + 1
    return dict(sorted(out.items()))
