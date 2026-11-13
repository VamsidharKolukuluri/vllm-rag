"""Query rewriting for retrieval (ANS-9): restate an issue in release-note vocabulary.

Release-note bullets are terse ("[Bugfix] GGUF: fix AttributeError ... (#21579)") while the
questions are long issue reports, so the bullet that holds the fix often shares few words
with the question (docs/experiments.md, ANS-9). A small model writes one or two lines in the
style of the fix entry being looked for; retrieval runs on the cleaned question plus those
lines. The selector and the answer model still see the original question.
"""

from __future__ import annotations

from typing import Any

from ..llm import LLM, LLMRequest

MAX_QUESTION_CHARS = 3000

SYSTEM_REWRITE = """You turn a vLLM GitHub issue into a search query for vLLM's release notes and docs.

Write one or two short lines in the style of a vLLM release-note entry for the change that
would resolve the issue, e.g. "[Bugfix] GGUF: fix AttributeError 'PosixPath' has no attribute
'startswith' when loading tokenizer" or "[Model] Add support for Ovis2.5". Name the component
(model, feature, kernel, API, flag), the symptom or error, and the kind of change (fix,
support, new flag). Use exact names from the issue: model ids, flags, error class names.
Don't guess version numbers or PR numbers. Reply with the lines only."""


def rewrite_query(question: str, llm: LLM, max_tokens: int) -> tuple[str, dict[str, Any]]:
    """The rewrite (empty if the call was refused) and the call's metadata."""
    req = LLMRequest(system=SYSTEM_REWRITE, user=question.strip()[:MAX_QUESTION_CHARS], max_tokens=max_tokens)
    resp = llm.complete(req)
    text = resp.text.strip()
    meta = {
        **llm.identity(),
        "text": text,
        "stop_reason": resp.stop_reason,
        "cached": resp.cached,
        "cache_key": llm.key(req) if hasattr(llm, "key") else None,
    }
    return text, meta


def rewrite_retrieval_check(cfg: Any, rewriter: LLM) -> dict[str, Any]:
    """ANS-9 stage 1, retrieval only: gold in the selection pool with and without the rewrite,
    and how often a gold release's shown chunk holds the gold PR. Writes
    data/eval/rewrite_retrieval.jsonl (per item, with the rewrite's cache key)."""
    import json
    import re
    from statistics import mean

    from ..evals.answers import _gold_hit
    from ..evals.metrics import bootstrap_ci
    from ..ingest.schema import read_jsonl, write_jsonl
    from .answer import SourceRetriever

    ret = SourceRetriever(cfg)
    rr = cfg.answer.llm_rerank
    depth = max([*rr.pool.values(), *cfg.answer.sources_per_list.values()])
    items = sorted(
        (i for i in read_jsonl(cfg.eval_dir / "labelled.jsonl") if i["answerable"]), key=lambda i: i["id"]
    )
    rows = []
    for it in items:
        version, _ = ret.resolve_version(it["query"], None)
        text, meta = rewrite_query(it["query"], rewriter, cfg.answer.query_rewrite.llm.max_tokens)
        prs = set(re.findall(r"#(\d{4,6})", it.get("answer") or ""))
        row: dict[str, Any] = {"id": it["id"], "rewrite": text, "llm": meta}
        for arm, extra in (("base", ""), ("rewrite", text)):
            lists = ret.ranked_lists(it["query"], version, set(it.get("exclude") or []), k=depth, extra=extra)
            gold = [
                ret.store.chunks[i]
                for i in ret._take(lists, rr.pool)
                if _gold_hit(
                    {"record_id": ret.store.chunks[i]["record_id"], "path": ret.store.chunks[i].get("path")},
                    it["gold"],
                )
            ]
            releases = [c for c in gold if c["source_type"] == "release_notes" and prs]
            row[arm] = {
                "gold_in_pool": float(bool(gold)),
                "gold_releases": len(releases),
                "release_chunk_has_pr": sum(any(f"#{p}" in c["text"] for p in prs) for c in releases),
            }
        rows.append(row)
    write_jsonl(cfg.eval_dir / "rewrite_retrieval.jsonl", rows)
    diffs = [r["rewrite"]["gold_in_pool"] - r["base"]["gold_in_pool"] for r in rows]
    lo, hi = bootstrap_ci(diffs, cfg.seed)
    result = {
        "rewriter": rewriter.identity(),
        "n": len(rows),
        **{
            arm: {
                "gold_in_pool": round(mean(r[arm]["gold_in_pool"] for r in rows), 4),
                "gold_releases": sum(r[arm]["gold_releases"] for r in rows),
                "release_chunk_has_pr": sum(r[arm]["release_chunk_has_pr"] for r in rows),
            }
            for arm in ("base", "rewrite")
        },
        "gold_in_pool_delta": {"mean": round(mean(diffs), 4), "ci95": [round(lo, 4), round(hi, 4)]},
        "gained": sum(d > 0 for d in diffs),
        "lost": sum(d < 0 for d in diffs),
    }
    (cfg.eval_dir / "rewrite_retrieval_result.json").write_text(json.dumps(result, indent=1) + "\n")
    return result
