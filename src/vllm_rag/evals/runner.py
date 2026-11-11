"""Run every retriever x retrieval variant over every eval set.

Variants (how results are assembled, independent of the scoring function):
- mixed:              one top-k over every source.
- per_source:         a separate ranked list per source type (docs / issues / release notes),
                      e.g. a UI with "Docs" and "Related issues" sections. A derived set is
                      scored on the list of its gold source type (all its gold is that type).
                      The `labelled` set has mixed gold types, and picking the list from the
                      gold would leak the label, so it searches all three lists (docs /
                      threads / release notes) and scores the best rank in any of them:
                      what a user scanning the three lists sees. That's 3 x k results shown
                      versus k for `mixed`; keep that in mind when comparing the two.
- per_source+version: per_source, and when the *query text* names a vLLM version (Phase 1
                      detector, never the gold label) that the docs actually cover, docs are
                      restricted to it. A version outside the pinned docs (e.g. a user on 0.8.1)
                      falls back to no version filter: filtering to it would leave no docs.

Retrievers: bm25, dense, hybrid (RRF), optionally hybrid+rerank, and `routed`: one retriever
per source list, chosen by `retrieval.routing` (docs -> dense, release notes -> bm25, threads ->
hybrid by default; in `mixed` it equals hybrid). Routing depends only on the list, never the
query or its gold.

Outputs (data/eval/results/<run>/):
- per_item.jsonl  item, retriever, variant, top-10 record ids, metrics. For error analysis.
- summary.json    mean + bootstrap 95% CI per metric, paired bootstrap deltas vs `mixed`,
                  and provenance (index manifest, eval-set hashes, rag config hash).
- summary.md      the same as tables.
"""

from __future__ import annotations

import hashlib
import json
import logging
from typing import Any

from ..ingest.schema import read_jsonl, write_jsonl
from ..ingest.versions import VersionDetector
from ..rag.config import RagConfig
from ..rag.indexes import BM25Index, ChunkStore, DenseIndex, rrf
from ..rag.query import preprocess_query
from ..rag.rerank import Reranker
from .labels import SOURCE_GROUPS
from .metrics import aggregate, collapse_to_records, paired_delta, score_item

log = logging.getLogger(__name__)

SETS = ("docs_link", "engine_args_version", "release_lookup", "labelled")
RETRIEVERS = ("bm25", "dense", "hybrid")
VARIANTS = ("mixed", "per_source", "per_source+version")
GOLD_SOURCE = {"docs_link": "docs", "engine_args_version": "docs", "release_lookup": "release_notes"}
HEADLINE = ("recall@1", "recall@5", "recall@10", "mrr@10", "wrong_version@1")
DELTA_METRICS = ("recall@5", "mrr@10")


def items_sha256(items: list[dict]) -> str:
    """Hash of what scoring depends on (id, query, gold, exclude), order-independent.
    Informational fields (e.g. `version`, `meta`) can change without invalidating comparisons."""
    keys = sorted(
        json.dumps([it["id"], it["query"], it["gold"], sorted(it.get("exclude") or [])], sort_keys=True)
        for it in items
    )
    return hashlib.sha256("\n".join(keys).encode()).hexdigest()


def in_split(item_id: str, split: str) -> bool:
    """Deterministic 50/50 dev/test split by hash of the item id (stable as sets grow)."""
    if split == "all":
        return True
    is_dev = int(hashlib.sha256(item_id.encode()).hexdigest(), 16) % 2 == 0
    return is_dev if split == "dev" else not is_dev


def _retrieve(
    bm25, dense, reranker, cfg: RagConfig, query: str, qvec, exclude: set[str], mask
) -> dict[str, list]:
    depth = cfg.retrieval.candidates
    lex = bm25.search(query, depth, exclude, depth, mask)
    sem = dense.search_vector(qvec, depth, exclude, depth, mask)
    ranked = {
        "bm25": lex,
        "dense": sem,
        "hybrid": rrf([lex, sem], depth, cfg.retrieval.rrf_k, cfg.retrieval.fusion_weights),
    }
    if reranker:
        ranked["hybrid+rerank"] = reranker.rerank(query, ranked["hybrid"], store=bm25.store)
    return ranked


def run_eval(
    cfg: RagConfig, name: str, retrievers=RETRIEVERS, variants=VARIANTS, split: str = "all"
) -> dict[str, Any]:
    store = ChunkStore.load(cfg.index_dir / "chunks.jsonl")
    bm25 = BM25Index.load(cfg.index_dir / "bm25", store)
    dense = DenseIndex.load(cfg.index_dir / "dense", store, cfg.embedding)
    k = cfg.retrieval.k
    reranker = Reranker(cfg.retrieval.rerank, cfg.embedding.device) if cfg.retrieval.rerank else None
    if reranker:
        retrievers = (*retrievers, "hybrid+rerank")
    retrievers = (*retrievers, "routed")
    detector = VersionDetector({v for c in store.chunks for v in c["versions"]})
    docs_versions = {v for c in store.chunks if c["source_type"] == "docs" for v in c["versions"]}

    out_dir = cfg.eval_dir / "results" / name
    rows: list[dict[str, Any]] = []
    summary: dict[str, Any] = {"sets": {}, "split": split}
    for set_name in SETS:
        path = cfg.eval_dir / f"{set_name}.jsonl"
        all_items = [it for it in read_jsonl(path) if in_split(it["id"], split)]
        # unanswerable labelled questions have no gold sources: Phase 3 (abstention) data
        items = [it for it in all_items if it["gold"].get("paths") or it["gold"].get("records")]
        if not items:
            continue
        queries = [preprocess_query(it["query"], cfg.retrieval.query_mode) for it in items]
        qvecs = dense.encode_queries(queries)
        scored: dict[str, list[dict[str, float]]] = {}
        version_detected = version_filtered = 0
        for item, query, qvec in zip(items, queries, qvecs, strict=True):
            exclude = set(item.get("exclude") or [])
            found = detector.detect(query)
            qversion = found[0].version if found else None
            version_detected += qversion is not None
            filter_version = qversion if qversion in docs_versions else None
            version_filtered += filter_version is not None
            # source lists per variant: one list (mixed) or one per source group
            group_names = [GOLD_SOURCE[set_name]] if set_name in GOLD_SOURCE else list(SOURCE_GROUPS)
            groups = [SOURCE_GROUPS[g] for g in group_names]
            lists = {
                "mixed": [None],
                "per_source": [store.mask(g) for g in groups],
                "per_source+version": [store.mask(g, filter_version) for g in groups],
            }

            for variant in variants:
                per_list = [
                    _retrieve(bm25, dense, reranker, cfg, query, qvec, exclude, mask)
                    for mask in lists[variant]
                ]
                if variant == "mixed":  # one list: routing by source doesn't apply; use hybrid
                    per_list[0]["routed"] = per_list[0]["hybrid"]
                else:
                    for g, ranked in zip(group_names, per_list, strict=True):
                        ranked["routed"] = ranked[cfg.retrieval.routing[g]]
                for r in retrievers:
                    tops = [
                        collapse_to_records([i for i, _ in ranked[r]], store.chunks, k) for ranked in per_list
                    ]
                    # best rank across the lists (a single list for derived sets and `mixed`)
                    candidates = [score_item(top, store.chunks, item) for top in tops]
                    metrics = {m: max(c[m] for c in candidates) for m in candidates[0]}
                    top = [i for t in tops for i in t]
                    scored.setdefault(f"{r}|{variant}", []).append(metrics)
                    rows.append(
                        {
                            "item": item["id"],
                            "set": set_name,
                            "retriever": r,
                            "variant": variant,
                            "query_version": qversion,
                            "version_filter": filter_version,
                            "top_records": [store.chunks[i]["record_id"] for i in top],
                            "top_chunks": [store.chunks[i]["chunk_id"] for i in top[:3]],
                            "metrics": metrics,
                        }
                    )
        results = {key: aggregate(vals, cfg.seed) for key, vals in scored.items()}
        for key, vals in scored.items():
            r, variant = key.split("|")
            if variant != "mixed" and f"{r}|mixed" in scored:
                results[key]["delta_vs_mixed"] = {
                    m: paired_delta(vals, scored[f"{r}|mixed"], m, cfg.seed) for m in DELTA_METRICS
                }
        summary["sets"][set_name] = {
            "n": len(items),
            "n_without_gold": len(all_items) - len(items),
            "queries_with_detected_version": version_detected,
            "queries_version_filtered": version_filtered,
            "file_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
            "items_sha256": items_sha256(all_items),
            "results": results,
        }
        log.info("%s: %d items", set_name, len(items))

    index_manifest = json.loads((cfg.index_dir / "manifest.json").read_text())
    summary["provenance"] = {
        "rag_config_sha256": cfg.config_sha256,
        "chunks_sha256": index_manifest["chunks"]["sha256"],
        "embedding": {k: index_manifest["dense"][k] for k in ("model", "revision", "embeddings_sha256")},
        "corpus_files_sha256": index_manifest["corpus_files_sha256"],
    }
    out_dir.mkdir(parents=True, exist_ok=True)
    write_jsonl(
        out_dir / "per_item.jsonl",
        [{**r, "id": f"{r['set']}|{r['retriever']}|{r['variant']}|{r['item']}"} for r in rows],
    )
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n")
    (out_dir / "summary.md").write_text(render_summary(summary, name))
    return summary


def render_summary(summary: dict[str, Any], name: str) -> str:
    lines = [f"# Retrieval eval: {name}", ""]
    for set_name, s in summary["sets"].items():
        lines += [
            f"## {set_name} (n={s['n']}; version named in {s['queries_with_detected_version']} queries, "
            f"{s['queries_version_filtered']} within docs coverage and filtered)",
            "",
        ]
        metrics = [m for m in HEADLINE if m in next(iter(s["results"].values()))]
        lines.append("| retriever | variant | " + " | ".join(metrics) + " | Δ mrr@10 vs mixed |")
        lines.append("|---|---|" + "---|" * (len(metrics) + 1))
        for key, agg in s["results"].items():
            r, variant = key.split("|")
            cells = [
                f"{agg[m]['mean']:.3f} [{agg[m]['ci95'][0]:.2f}–{agg[m]['ci95'][1]:.2f}]" for m in metrics
            ]
            d = agg.get("delta_vs_mixed", {}).get("mrr@10")
            delta = f"{d['mean']:+.3f} [{d['ci95'][0]:+.2f}, {d['ci95'][1]:+.2f}]" if d else "—"
            lines.append(f"| {r} | {variant} | " + " | ".join(cells) + f" | {delta} |")
        lines.append("")
    lines.append(
        "Values: mean [bootstrap 95% CI]; Δ: paired bootstrap vs the same retriever's `mixed` run. "
        "Record-level: chunks collapse to their source record."
    )
    return "\n".join(lines) + "\n"
