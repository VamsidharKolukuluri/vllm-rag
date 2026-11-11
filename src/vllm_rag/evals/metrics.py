"""Record-level retrieval metrics with bootstrap confidence intervals.

Chunks are collapsed to their parent record (first occurrence wins) before scoring, so a
record with many matching chunks counts once. That's what a user sees: distinct sources.
"""

from __future__ import annotations

import random
from statistics import mean
from typing import Any


def is_relevant(chunk: dict[str, Any], gold: dict[str, list[str]]) -> bool:
    return chunk["record_id"] in gold.get("records", ()) or (chunk.get("path") or "") in gold.get("paths", ())


def collapse_to_records(chunk_ids: list[int], chunks: list[dict], k: int) -> list[int]:
    """First chunk of each distinct record, in rank order, up to k records."""
    seen: set[str] = set()
    out = []
    for i in chunk_ids:
        rid = chunks[i]["record_id"]
        if rid not in seen:
            seen.add(rid)
            out.append(i)
            if len(out) == k:
                break
    return out


def score_item(
    ranked: list[int], chunks: list[dict], item: dict[str, Any], ks=(1, 3, 5, 10)
) -> dict[str, float]:
    rel = [is_relevant(chunks[i], item["gold"]) for i in ranked]
    first = next((r for r, hit in enumerate(rel, start=1) if hit), None)
    out = {f"recall@{k}": float(any(rel[:k])) for k in ks}
    out["mrr@10"] = 1.0 / first if first and first <= 10 else 0.0
    if item["set"] == "engine_args_version" and ranked:
        top = chunks[ranked[0]]
        # the right page but the wrong release: the failure version-aware retrieval must fix
        out["wrong_version@1"] = float(
            top.get("path") == "docs/configuration/engine_args.md" and not is_relevant(top, item["gold"])
        )
    return out


def bootstrap_ci(values: list[float], seed: int, n: int = 2000, alpha: float = 0.05) -> tuple[float, float]:
    if not values:
        return (0.0, 0.0)
    rng = random.Random(seed)
    means = sorted(mean(rng.choices(values, k=len(values))) for _ in range(n))
    return (means[int(n * alpha / 2)], means[int(n * (1 - alpha / 2)) - 1])


def paired_delta(a: list[dict], b: list[dict], metric: str, seed: int, n: int = 2000) -> dict[str, Any]:
    """Mean of per-item differences a - b with a paired bootstrap 95% CI (same items, resampled jointly)."""
    diffs = [x[metric] - y[metric] for x, y in zip(a, b, strict=True)]
    lo, hi = bootstrap_ci(diffs, seed, n)
    return {"mean": round(mean(diffs), 4), "ci95": [round(lo, 4), round(hi, 4)]}


def aggregate(per_item: list[dict[str, float]], seed: int) -> dict[str, Any]:
    if not per_item:
        return {"n": 0}
    out: dict[str, Any] = {"n": len(per_item)}
    for metric in per_item[0]:
        vals = [p[metric] for p in per_item]
        lo, hi = bootstrap_ci(vals, seed)
        out[metric] = {"mean": round(mean(vals), 4), "ci95": [round(lo, 4), round(hi, 4)]}
    return out
