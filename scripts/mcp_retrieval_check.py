"""Check the MCP server's tools against the evaluated retrieval, with no LLM or API calls.

For the 250 held-out labelled questions it runs the exact code path behind the tools
(`VllmRagTools.search_sources` / `candidate_pool`, same config as `vllm-rag-mcp`) and reports:
- parity: search_vllm returns the same source records, in the same order, as the recorded
  ANS-3 answer run (data/eval/answers/ans_dedupe), so its published retrieval numbers apply;
- gold_in_context: a gold source among search_vllm's 8 sources (answerable questions);
- gold_in_pool: a gold source among search_vllm_candidates' pool, the ceiling for an agent
  that picks sources from it (ANS-8 measured a model picking 8 from this pool at 0.64).

Usage: uv run --extra mcp python scripts/mcp_retrieval_check.py [--out reference/mcp_retrieval_check.json]
"""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

from vllm_rag.evals.metrics import is_relevant
from vllm_rag.mcp_server import _LazyTools


def mean_ci(xs: list[float], seed: int = 13, n: int = 2000) -> dict:
    rng = random.Random(seed)
    boots = sorted(sum(rng.choices(xs, k=len(xs))) / len(xs) for _ in range(n))
    return {
        "mean": round(sum(xs) / len(xs), 3),
        "ci95": [round(boots[int(0.025 * n)], 3), round(boots[int(0.975 * n)], 3)],
        "n": len(xs),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", type=Path, default=Path("config/rag.yaml"))
    ap.add_argument("--recorded", type=Path, default=Path("data/eval/answers/ans_dedupe/per_item.jsonl"))
    ap.add_argument("--out", type=Path, default=Path("reference/mcp_retrieval_check.json"))
    args = ap.parse_args()

    tools = _LazyTools(args.config, None, False, release_bullets=3).tools
    cfg = tools.r.cfg
    items = [json.loads(line) for line in (cfg.eval_dir / "labelled.jsonl").open()]
    recorded = {}
    if args.recorded.exists():
        recorded = {r["id"]: r["sources"] for r in map(json.loads, args.recorded.open())}

    chunks = tools.r.store.chunks
    same, compared, in_ctx, in_pool, pool_sizes = 0, 0, [], [], []
    mismatches = []
    for item in sorted(items, key=lambda it: it["id"]):
        exclude = set(item.get("exclude") or [])
        sources, _, _ = tools.search_sources(item["query"], None, exclude)
        ids = [s.record_id for s in sources]
        if item["id"] in recorded:
            compared += 1
            if ids == recorded[item["id"]]:
                same += 1
            else:
                mismatches.append(item["id"])
        if item["answerable"]:
            gold = item["gold"]
            in_ctx.append(
                float(any(is_relevant({"record_id": s.record_id, "path": s.path}, gold) for s in sources))
            )
            pool, _, _ = tools.candidate_pool(item["query"], None, exclude)
            pool_sizes.append(len(pool))
            in_pool.append(float(any(is_relevant(chunks[i], gold) for i in pool)))

    out = {
        "config": str(args.config),
        "release_bullets": 3,
        "items": len(items),
        "parity_with_recorded_ans3": {
            "compared": compared,
            "identical_sources": same,
            "mismatched_ids": mismatches[:20],
        },
        "gold_in_context_search_vllm": mean_ci(in_ctx),
        "gold_in_pool_search_vllm_candidates": mean_ci(in_pool),
        "mean_pool_size": round(sum(pool_sizes) / len(pool_sizes), 1),
    }
    args.out.write_text(json.dumps(out, indent=2) + "\n")
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
