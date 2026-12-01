"""Score the LangChain pipeline on the same eval items, with the same scoring code, and pair
it against a recorded run of the hand-built pipeline.

Two variants from `evals/runner.py` are ported: `mixed` (one list over every source) and
`per_source` (one list per source group; the labelled set takes its best rank across the three
lists). The docs version filter is not ported.

BM25 runs twice: with LangChain's default tokenizer (`str.split`) and with the hand-built
pipeline's (stopwords + Snowball), so the cost of the default is separated from the cost of
the BM25 implementation.

Each leg (BM25 or dense, per source scope) is retrieved once and cached; hybrid is
`EnsembleRetriever.weighted_reciprocal_rank` over those two lists, which is the fusion the
ensemble runs on `invoke` (tests/test_lc.py checks they agree).
"""

from __future__ import annotations

import json
import logging
import time
from pathlib import Path
from statistics import mean
from typing import Any

import numpy as np

from ..evals.metrics import aggregate, collapse_to_records, paired_delta, score_item
from ..evals.runner import GOLD_SOURCE, SETS, in_split
from ..ingest.schema import read_jsonl, write_jsonl
from ..rag.config import RagConfig
from ..rag.indexes import BM25Index, ChunkStore
from ..rag.query import preprocess_query
from . import pipeline as P

log = logging.getLogger(__name__)

VARIANTS = ("mixed", "per_source")
FLAVORS = ("default", "stemmed")
RETRIEVERS = ("bm25(default)", "bm25(stemmed)", "dense", "hybrid(default)", "hybrid(stemmed)")
# which hand-built retriever each LangChain one is paired against
CUSTOM_OF = {
    "bm25(default)": "bm25",
    "bm25(stemmed)": "bm25",
    "dense": "dense",
    "hybrid(default)": "hybrid",
    "hybrid(stemmed)": "hybrid",
}
METRICS = ("recall@1", "recall@5", "recall@10", "mrr@10")


def load_items(cfg: RagConfig, limit: int | None = None) -> list[dict]:
    """The items `evals/runner.py` scores: every set, only questions that have gold sources."""
    items = []
    for set_name in SETS:
        path = cfg.eval_dir / f"{set_name}.jsonl"
        if not path.exists():
            continue
        rows = [it for it in read_jsonl(path) if in_split(it["id"], "all")]
        rows = [it for it in rows if it["gold"].get("paths") or it["gold"].get("records")]
        for it in rows[:limit] if limit else rows:
            items.append({**it, "set": set_name})
    return items


def scopes_of(item: dict) -> list[str]:
    """Source groups whose list this item is scored on in the per_source variant."""
    return [GOLD_SOURCE[item["set"]]] if item["set"] in GOLD_SOURCE else list(P.GROUPS)


class LegCache:
    """Ranked chunk rows per (leg, scope, item), kept on disk so a stopped run resumes."""

    def __init__(self, path: Path) -> None:
        self.path = path
        saved = json.loads(path.read_text()) if path.exists() else {}
        self.data: dict[str, dict[str, list[int]]] = saved.get("ranks", {})
        # mean ms per query per leg, and BM25 build seconds: measured when a leg first runs
        self.ms: dict[str, float] = saved.get("ms_per_query", {})
        self.build: dict[str, float] = saved.get("build_seconds", {})

    def save(self) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        out = {"ranks": self.data, "ms_per_query": self.ms, "build_seconds": self.build}
        self.path.write_text(json.dumps(out))

    def run(self, leg: str, scope: str | None, todo: list[dict], retrieve) -> None:
        key = f"{leg}|{scope or 'all'}"
        have = self.data.setdefault(key, {})
        missing = [it for it in todo if it["id"] not in have]
        if not missing:
            return
        t0 = time.perf_counter()
        for n, it in enumerate(missing, 1):
            have[it["id"]] = retrieve(it)
            if n % 100 == 0:
                log.info("%s: %d / %d", key, n, len(missing))
        if len(missing) == len(todo):  # a resumed, partial leg would not give a fair mean
            self.ms[key] = round(1000 * (time.perf_counter() - t0) / len(missing), 2)
        self.save()

    def get(self, leg: str, scope: str | None, item: dict) -> list[int]:
        return self.data[f"{leg}|{scope or 'all'}"][item["id"]]


def retrieve_legs(cfg: RagConfig, items: list[dict], docs, chroma, cache: LegCache) -> None:
    depth = cfg.retrieval.candidates
    queries = {it["id"]: preprocess_query(it["query"], cfg.retrieval.query_mode) for it in items}
    scopes: list[str | None] = [None, *P.GROUPS]

    def todo(scope: str | None) -> list[dict]:
        return [it for it in items if scope is None or scope in scopes_of(it)]

    def run(leg: str, scope: str | None, inner_for) -> None:
        def retrieve(it: dict) -> list[int]:
            exclude = frozenset(it.get("exclude") or [])
            guarded = P.WithoutRecords(inner=inner_for(exclude), exclude=exclude, depth=depth)
            return P.chunk_ids(guarded.invoke(queries[it["id"]]))

        cache.run(leg, scope, todo(scope), retrieve)

    for scope in scopes:
        run("dense", scope, lambda ex, s=scope: P.dense_retriever(chroma, s, ex, depth + 50))
    for flavor in FLAVORS:
        tokenizer = P.stemmed_tokenizer() if flavor == "stemmed" else None
        for scope in scopes:
            key = f"bm25({flavor})|{scope or 'all'}"
            if all(it["id"] in cache.data.get(key, {}) for it in todo(scope)):
                continue
            t = time.perf_counter()
            scoped = [d for d in docs if scope is None or d.metadata["group"] == scope]
            lexical = P.bm25_retriever(scoped, depth + 50, tokenizer)
            cache.build[key] = round(time.perf_counter() - t, 1)
            log.info("built %s over %d chunks in %.0fs", key, len(scoped), time.perf_counter() - t)
            run(f"bm25({flavor})", scope, lambda ex, r=lexical: r)
            del lexical


def ranked_lists(cfg: RagConfig, item: dict, scope: str | None, docs, cache: LegCache, fuser) -> dict:
    """Every retriever's ranked chunk rows for one item in one scope."""
    depth = cfg.retrieval.candidates
    out = {"dense": cache.get("dense", scope, item)}
    for flavor in FLAVORS:
        lex = cache.get(f"bm25({flavor})", scope, item)
        out[f"bm25({flavor})"] = lex
        fused = fuser.weighted_reciprocal_rank([[docs[i] for i in lex], [docs[i] for i in out["dense"]]])
        out[f"hybrid({flavor})"] = P.chunk_ids(fused)[:depth]
    return out


def score(cfg: RagConfig, items: list[dict], store: ChunkStore, docs, cache: LegCache, fuser) -> list[dict]:
    k = cfg.retrieval.k
    rows = []
    for item in items:
        lists = {
            "mixed": [ranked_lists(cfg, item, None, docs, cache, fuser)],
            "per_source": [ranked_lists(cfg, item, s, docs, cache, fuser) for s in scopes_of(item)],
        }
        for variant in VARIANTS:
            for r in RETRIEVERS:
                tops = [collapse_to_records(ranked[r], store.chunks, k) for ranked in lists[variant]]
                per_list = [score_item(top, store.chunks, item) for top in tops]
                metrics = {m: max(c[m] for c in per_list) for m in per_list[0]}
                rows.append(
                    {
                        "id": f"{item['set']}|{r}|{variant}|{item['id']}",
                        "item": item["id"],
                        "set": item["set"],
                        "retriever": r,
                        "variant": variant,
                        "top_records": [store.chunks[i]["record_id"] for t in tops for i in t],
                        "metrics": metrics,
                    }
                )
    return rows


# ---------------------------------------------------------------------- comparison


def compare(rows: list[dict], custom_rows: list[dict], seed: int) -> dict[str, Any]:
    """Per set / variant / retriever: both means, and the paired difference on shared items."""
    custom = {(r["set"], r["retriever"], r["variant"], r["item"]): r["metrics"] for r in custom_rows}
    grouped: dict[tuple[str, str, str], list[dict]] = {}
    for r in rows:
        grouped.setdefault((r["set"], r["variant"], r["retriever"]), []).append(r)
    out: dict[str, Any] = {}
    for (set_name, variant, retriever), group in grouped.items():
        ours = [g["metrics"] for g in group]
        entry: dict[str, Any] = {"n": len(group), "langchain": aggregate(ours, seed)}
        theirs = [custom.get((set_name, CUSTOM_OF[retriever], variant, g["item"])) for g in group]
        if all(t is not None for t in theirs):
            entry["hand_built"] = aggregate(theirs, seed)
            entry["delta"] = {m: paired_delta(ours, theirs, m, seed) for m in ("recall@5", "mrr@10")}
        else:
            entry["unpaired"] = sum(t is None for t in theirs)
        out.setdefault(set_name, {}).setdefault(variant, {})[retriever] = entry
    return out


# -------------------------------------------------------------------------- checks


def embedding_parity(embeddings: P.ReusedEmbeddings, store: ChunkStore, vectors: np.ndarray, n: int = 200):
    """Does LangChain's embedding wrapper reproduce the stored chunk vectors? (cosine per chunk)"""
    rows = np.linspace(0, len(store) - 1, n).astype(int)
    fresh = np.asarray(embeddings.inner.embed_documents([store.chunks[i]["text"] for i in rows]))
    cos = np.sum(fresh * vectors[rows], axis=1)
    return {
        "chunks": int(n),
        "min_cosine": round(float(cos.min()), 6),
        "mean_cosine": round(float(cos.mean()), 6),
    }


def ann_overlap(items: list[dict], cache: LegCache, embeddings, cfg: RagConfig, vectors: np.ndarray, store):
    """Chroma's HNSW top 10 against exact search with the same query vector (no source filter)."""
    overlaps = []
    for it in items:
        query = preprocess_query(it["query"], cfg.retrieval.query_mode)
        scores = vectors @ np.asarray(embeddings.embed_query(query), dtype=np.float32)
        exclude = set(it.get("exclude") or [])
        exact = [int(i) for i in np.argsort(-scores)[:60] if store.record_of[int(i)] not in exclude][:10]
        overlaps.append(len(set(exact) & set(cache.get("dense", None, it)[:10])) / 10)
    return {"queries": len(overlaps), "mean_overlap_at_10": round(mean(overlaps), 4)}


def hand_built_latency(cfg: RagConfig, items: list[dict], store, vectors, embeddings) -> dict[str, float]:
    """Milliseconds per query for the hand-built legs on the same queries, no source filter."""
    bm25 = BM25Index.load(cfg.index_dir / "bm25", store)
    depth = cfg.retrieval.candidates
    lex, sem = [], []
    for it in items:
        query = preprocess_query(it["query"], cfg.retrieval.query_mode)
        qvec = np.asarray(embeddings.embed_query(query), dtype=np.float32)
        t = time.perf_counter()
        bm25.search(query, depth, set(it.get("exclude") or []), depth)
        lex.append(time.perf_counter() - t)
        t = time.perf_counter()
        scores = vectors @ qvec
        np.argpartition(-scores, depth + 50)[: depth + 50]
        sem.append(time.perf_counter() - t)
    return {"bm25": round(1000 * mean(lex), 2), "dense_search_only": round(1000 * mean(sem), 2)}


# ----------------------------------------------------------------------------- run


def run_lc_eval(
    cfg: RagConfig, name: str = "langchain", custom_run: str = "v4_relabel", limit: int | None = None
) -> dict[str, Any]:
    store = ChunkStore.load(cfg.index_dir / "chunks.jsonl")
    vectors = np.load(cfg.index_dir / "dense" / "embeddings.npy")
    docs = P.to_documents(store.chunks)
    embeddings = P.ReusedEmbeddings(
        P.hf_embeddings(cfg.embedding), [c["text"] for c in store.chunks], vectors
    )
    chroma = P.build_chroma(cfg.index_dir / "chroma", docs, embeddings)

    items = load_items(cfg, limit)
    out_dir = cfg.eval_dir / "results" / name
    cache = LegCache(out_dir / "legs.json")
    retrieve_legs(cfg, items, docs, chroma, cache)
    fuser = P.ensemble(chroma.as_retriever(), chroma.as_retriever(), cfg.retrieval.rrf_k)
    rows = score(cfg, items, store, docs, cache, fuser)
    write_jsonl(out_dir / "per_item.jsonl", rows)

    custom_path = cfg.eval_dir / "results" / custom_run / "per_item.jsonl"
    custom_rows = list(read_jsonl(custom_path)) if custom_path.exists() else []
    index_manifest = json.loads((cfg.index_dir / "manifest.json").read_text())
    summary = {
        "hand_built_run": custom_run if custom_rows else None,
        "sets": compare(rows, custom_rows, cfg.seed),
        "checks": {
            "embedding_parity": embedding_parity(embeddings, store, vectors),
            "chroma_vs_exact": ann_overlap(items, cache, embeddings, cfg, vectors, store),
            "chroma_build": P.build_stats(cfg.index_dir / "chroma"),
        },
        "ms_per_query": {
            "langchain": dict(sorted(cache.ms.items())),
            "hand_built": hand_built_latency(cfg, items, store, vectors, embeddings),
        },
        "build_seconds": dict(sorted(cache.build.items())),
        "provenance": {
            "rag_config_sha256": cfg.config_sha256,
            "chunks_sha256": index_manifest["chunks"]["sha256"],
            "embeddings_sha256": index_manifest["dense"]["embeddings_sha256"],
            "packages": package_versions(),
        },
    }
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n")
    return summary


def package_versions() -> dict[str, str]:
    from importlib.metadata import version

    names = ("langchain-core", "langchain-community", "langchain-classic", "langchain-chroma",
             "langchain-huggingface", "chromadb", "rank-bm25")  # fmt: skip
    return {n: version(n) for n in names}


def render(summary: dict[str, Any]) -> str:
    lines = [
        "# LangChain pipeline vs the hand-built one",
        "",
        f"Hand-built numbers are the recorded run `{summary['hand_built_run']}`. Same chunks, same "
        "embedding model, same items, same scoring code. Values are MRR@10 (mean), and Δ is "
        "LangChain minus hand-built on the same items with a paired bootstrap 95% CI.",
        "",
    ]
    for set_name, variants in summary["sets"].items():
        n = next(iter(next(iter(variants.values())).values()))["n"]
        lines += [
            f"## {set_name} (n={n})",
            "",
            "| variant | LangChain retriever | LangChain | hand-built | Δ MRR@10 | Δ recall@5 |",
            "|---|---|---:|---:|---:|---:|",
        ]
        for variant, by_retriever in variants.items():
            for retriever, e in by_retriever.items():
                lc = e["langchain"]["mrr@10"]["mean"]
                if "delta" not in e:
                    lines.append(f"| {variant} | {retriever} | {lc:.3f} | – | – | – |")
                    continue
                d, r5 = e["delta"]["mrr@10"], e["delta"]["recall@5"]
                lines.append(
                    f"| {variant} | {retriever} | {lc:.3f} | {e['hand_built']['mrr@10']['mean']:.3f} "
                    f"| {d['mean']:+.3f} [{d['ci95'][0]:+.3f}, {d['ci95'][1]:+.3f}] "
                    f"| {r5['mean']:+.3f} [{r5['ci95'][0]:+.3f}, {r5['ci95'][1]:+.3f}] |"
                )
        lines.append("")
    c = summary["checks"]
    lines += [
        "## Checks",
        "",
        f"- LangChain's `HuggingFaceEmbeddings` reproduces the stored chunk vectors: minimum cosine "
        f"{c['embedding_parity']['min_cosine']} over {c['embedding_parity']['chunks']} chunks.",
        f"- Chroma (HNSW) top 10 against exact search with the same query vector: "
        f"{100 * c['chroma_vs_exact']['mean_overlap_at_10']:.1f}% overlap over "
        f"{c['chroma_vs_exact']['queries']} queries.",
        f"- Chroma was filled in {c['chroma_build']['seconds']} s with {c['chroma_build']['reused']} "
        f"vectors reused from the existing index and {c['chroma_build']['computed']} computed fresh.",
        "",
        "## Milliseconds per query",
        "",
        "| leg, source scope | LangChain |",
        "|---|---:|",
        *[f"| {k.replace('|', ', ')} | {v} |" for k, v in summary["ms_per_query"]["langchain"].items()],
        "",
        f"Hand-built, all sources: BM25 {summary['ms_per_query']['hand_built']['bm25']} ms, dense search "
        f"{summary['ms_per_query']['hand_built']['dense_search_only']} ms (query embedding excluded). The "
        "LangChain dense figures include embedding the query the first time it is seen, on CPU.",
        "",
    ]
    return "\n".join(lines)
