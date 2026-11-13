"""Answer evals on the labelled real-question set: deterministic checks, no LLM judge.

Per item (all 250 labelled rows, answerable and not; the question's own thread is excluded):
- abstained / abstain_correct: the model declined, and whether declining was right
  (gold `answerable` = n). Abstention is the "I don't know" behaviour Phase 3 must show.
- citation_valid: an answer cites at least one source and every cited number exists.
- gold_in_context: a gold source is among the sources the model was given (retrieval ceiling).
- cited_gold: the answer cites a gold source. Reported overall and given gold_in_context,
  which separates retrieval failures from generation failures.
- version_hit: for items whose gold answer names a vLLM version (0.x), the answer names one
  of them (e.g. the release with the fix).
- unsupported_version: the answer names a vLLM version that appears in neither the question
  nor any source. A cheap, deterministic hallucination check.

Metrics that don't apply to an item are None and left out of that metric's mean, so paired
comparisons run over the items where both runs have a value. Correctness against the gold
answer is the LLM judge's `judge_score` (evals/judge.py), added by `eval judge` and reported only
once its agreement with human grades clears the bar set there.
"""

from __future__ import annotations

import hashlib
import json
import logging
import re
from collections import Counter
from statistics import mean
from typing import Any

from ..ingest.schema import read_jsonl, write_jsonl
from ..llm import LLM
from ..rag.answer import SourceRetriever, answer_question
from ..rag.config import RagConfig
from .metrics import bootstrap_ci, is_relevant, paired_delta

log = logging.getLogger(__name__)

# vLLM versions are 0.x. A bare match needs three parts (0.10.1, 0.9.0.1, 0.8.5.post1);
# two-part forms count only after "v", "vLLM", "version" or "release", so settings such as
# `--gpu-memory-utilization 0.95` aren't read as versions.
_VER3 = re.compile(r"(?<![\w.])v?(0\.\d{1,2}\.\d{1,2}(?:\.\d)?(?:\.post\d+)?)(?!\.?\d)")
_VER2 = re.compile(r"(?:\bv|\bvllm\s+v?|\bversion\s+v?|\brelease\s+v?)(0\.\d{1,2})(?!\.?\d)", re.IGNORECASE)

METRICS = (
    "abstain_correct",
    "abstained_unanswerable",
    "abstained_answerable",
    "citation_valid",
    "gold_in_context",
    "cited_gold",
    "cited_gold_given_context",
    "version_hit",
    "unsupported_version",
    "judge_score",  # filled in by `eval judge` (evals/judge.py)
)


def vllm_versions(text: str) -> set[str]:
    text = text or ""
    return {m.group(1) for m in _VER3.finditer(text)} | {m.group(1) for m in _VER2.finditer(text)}


def _gold_hit(source: dict[str, Any], gold: dict[str, list[str]]) -> bool:
    return is_relevant({"record_id": source["record_id"], "path": source.get("path")}, gold)


def score_answer(item: dict[str, Any], ans: dict[str, Any]) -> dict[str, float | None]:
    answerable = bool(item["answerable"])
    abstained = ans["abstained"]
    out: dict[str, float | None] = dict.fromkeys(METRICS)
    out["abstain_correct"] = float(abstained == (not answerable))
    if not answerable:
        out["abstained_unanswerable"] = float(abstained)
    else:
        out["abstained_answerable"] = float(abstained)
        in_ctx = any(_gold_hit(s, item["gold"]) for s in ans["sources"])
        cited = [s for s in ans["sources"] if s["n"] in ans["citations"]]
        hit = float(not abstained and any(_gold_hit(s, item["gold"]) for s in cited))
        out["gold_in_context"] = float(in_ctx)
        out["cited_gold"] = hit
        out["cited_gold_given_context"] = hit if in_ctx else None
        gold_versions = vllm_versions(item.get("answer") or "")
        if gold_versions:
            found = vllm_versions(ans["text"])
            out["version_hit"] = float(
                not abstained and any(g == f or f.startswith(g + ".") for g in gold_versions for f in found)
            )
    if not abstained:
        out["citation_valid"] = float(bool(ans["citations"]) and not ans["invalid_citations"])
        seen = " ".join([item["query"], *(s["text"] for s in ans["sources"])])
        known = vllm_versions(seen) | {v for s in ans["sources"] for v in s["versions"] + s["fixed_in"]}
        out["unsupported_version"] = float(bool(vllm_versions(ans["text"]) - known))
    return out


def summarize(rows: list[dict[str, Any]], seed: int) -> dict[str, Any]:
    out: dict[str, Any] = {"n": len(rows)}
    for m in METRICS:
        vals = [r["metrics"][m] for r in rows if r["metrics"].get(m) is not None]
        if vals:
            lo, hi = bootstrap_ci(vals, seed)
            out[m] = {"mean": round(mean(vals), 4), "ci95": [round(lo, 4), round(hi, 4)], "n": len(vals)}
    abstained = [r for r in rows if r["abstained"]]
    out["abstain_precision"] = (
        round(mean(float(not r["answerable"]) for r in abstained), 4) if abstained else None
    )
    out["stop_reasons"] = dict(Counter(r["llm"]["stop_reason"] for r in rows))
    out["llm_seconds_mean"] = round(mean(r["llm"]["seconds"] for r in rows), 2)
    out["cached"] = sum(r["llm"]["cached"] for r in rows)
    return out


def run_answer_eval(cfg: RagConfig, llm: LLM, name: str, limit: int | None = None) -> dict[str, Any]:
    path = cfg.eval_dir / "labelled.jsonl"
    items = sorted(read_jsonl(path), key=lambda it: it["id"])
    if limit:
        items = items[:limit]
    retriever = SourceRetriever(cfg)
    from ..llm import make_llm

    offline = getattr(llm, "offline", False)
    if cfg.answer.llm_rerank.enabled:
        retriever.selector = make_llm(cfg.answer.llm_rerank.llm, cfg.answer.cache_dir, offline)
    if cfg.answer.query_rewrite.enabled:
        retriever.rewriter = make_llm(cfg.answer.query_rewrite.llm, cfg.answer.cache_dir, offline)
    rows = []
    for n, item in enumerate(items, start=1):
        a = answer_question(retriever, llm, item["query"], exclude=set(item.get("exclude") or []))
        ans = {
            "text": a.text,
            "abstained": a.abstained,
            "citations": a.citations,
            "invalid_citations": a.invalid_citations,
            "version": a.version,
            "sources": [
                {
                    k: getattr(s, k)
                    for k in ("n", "record_id", "source_type", "path", "versions", "fixed_in", "text")
                }
                for s in a.sources
            ],
        }
        rows.append(
            {
                "id": item["id"],
                "answerable": item["answerable"],
                "abstained": a.abstained,
                "version": a.version,
                "answer": a.text,
                "citations": a.citations,
                "sources": [s.record_id for s in a.sources],
                "llm": a.llm,
                **({"selection": a.selection} if a.selection else {}),
                **({"rewrite": a.rewrite} if a.rewrite else {}),
                "metrics": score_answer(item, ans),
            }
        )
        if n % 10 == 0:
            log.info("%d/%d answered", n, len(items))
    summary = {
        "name": name,
        "items_sha256": hashlib.sha256("\n".join(r["id"] for r in rows).encode()).hexdigest(),
        "labels_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
        "llm": llm.identity(),
        "answer_config": json.loads(cfg.answer.model_dump_json()),
        "rag_config_sha256": cfg.config_sha256,
        "results": summarize(rows, cfg.seed),
    }
    out_dir = cfg.eval_dir / "answers" / name
    out_dir.mkdir(parents=True, exist_ok=True)
    write_jsonl(out_dir / "per_item.jsonl", rows)
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n")
    (out_dir / "summary.md").write_text(render_answer_summary(summary))
    return summary


LABELS = {
    "abstain_correct": "abstention correct (all)",
    "abstained_unanswerable": "abstained, on unanswerable (recall)",
    "abstained_answerable": "abstained, on answerable (false abstain)",
    "citation_valid": "citations valid, on answered",
    "gold_in_context": "gold source in context, on answerable",
    "cited_gold": "cited a gold source, on answerable",
    "cited_gold_given_context": "cited a gold source, when gold in context",
    "version_hit": "names the gold version, when gold names one",
    "unsupported_version": "names an unsupported version, on answered (lower is better)",
    "judge_score": "LLM judge: correct vs gold (1 / partial 0.5 / 0), on answerable",
}


def render_answer_summary(summary: dict[str, Any]) -> str:
    r = summary["results"]
    lines = [
        f"# Answer eval: {summary['name']}",
        "",
        f"LLM: `{json.dumps(summary['llm'], sort_keys=True)}`, prompt `{summary['answer_config']['prompt']}`, "
        f"sources per list {summary['answer_config']['sources_per_list']}",
        "",
        "| metric | mean [95% CI] | n |",
        "|---|---|---|",
    ]
    for m in METRICS:
        if m in r:
            lines.append(
                f"| {LABELS[m]} | {r[m]['mean']:.3f} [{r[m]['ci95'][0]:.2f}–{r[m]['ci95'][1]:.2f}] | {r[m]['n']} |"
            )
    lines += [
        "",
        f"Abstention precision (point estimate): {r['abstain_precision']}. "
        f"Stop reasons: {r['stop_reasons']}. Mean LLM seconds: {r['llm_seconds_mean']} "
        f"({r['cached']} of {r['n']} from cache).",
    ]
    return "\n".join(lines) + "\n"


def compare_answer_runs(results_dir, baseline: str, candidate: str, seed: int) -> str:
    load = lambda n: {r["id"]: r for r in read_jsonl(results_dir / n / "per_item.jsonl")}  # noqa: E731
    a, b = load(baseline), load(candidate)
    if set(a) != set(b):
        raise ValueError(f"{baseline} and {candidate} were run on different items")
    lines = [
        f"# {candidate} vs {baseline} (paired, candidate − baseline)",
        "",
        "| metric | n | Δ [95% CI] |",
        "|---|---|---|",
    ]
    for m in METRICS:
        ids = [
            i for i in sorted(a) if a[i]["metrics"].get(m) is not None and b[i]["metrics"].get(m) is not None
        ]
        if not ids:
            continue
        d = paired_delta([b[i]["metrics"] for i in ids], [a[i]["metrics"] for i in ids], m, seed)
        sig = d["ci95"][0] > 0 or d["ci95"][1] < 0
        cell = f"{d['mean']:+.3f} [{d['ci95'][0]:+.2f}, {d['ci95'][1]:+.2f}]"
        lines.append(f"| {LABELS[m]} | {len(ids)} | {'**' + cell + '**' if sig else cell} |")
    lines += [
        "",
        "Bold: the paired-bootstrap 95% CI excludes 0. Conditional metrics compare items where both runs have a value.",
    ]
    return "\n".join(lines) + "\n"


def verify_answer_summary(summary: dict[str, Any], reference: dict[str, Any], tol: float) -> dict[str, Any]:
    """Compare an answer run to a committed reference: same labelled items, metric means within tol."""
    failures = []
    for field in ("items_sha256", "labels_sha256"):
        if summary.get(field) != reference.get(field):
            failures.append(f"{field} differs: the labelled set isn't the reference's")
    checked = 0
    for m in METRICS:
        ref, run = reference["results"].get(m), summary["results"].get(m)
        if ref is None:
            continue
        checked += 1
        if run is None or abs(run["mean"] - ref["mean"]) > tol or run["n"] != ref["n"]:
            failures.append(
                f"{m}: {run and run['mean']} (n={run and run['n']}) vs {ref['mean']} (n={ref['n']})"
            )
    return {"metrics_checked": checked, "tolerance": tol, "failures": failures, "ok": not failures}
