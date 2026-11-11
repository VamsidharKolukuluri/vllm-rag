"""Paired comparison of two eval runs over the same eval items.

For each (set, retriever, variant) present in both runs, the per-item metric difference
(candidate - baseline) is bootstrapped over items. A change counts as significant when the
95% CI excludes 0. Runs must share eval items (id, query, gold, exclude, via `items_sha256`;
the whole file for older runs); mismatched sets are refused rather than compared on
different items.
"""

from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path
from typing import Any

from ..ingest.schema import read_jsonl
from .metrics import paired_delta

METRICS = ("recall@1", "recall@5", "mrr@10")


def compare_runs(results_dir: Path, baseline: str, candidate: str, seed: int) -> dict[str, Any]:
    sa = json.loads((results_dir / baseline / "summary.json").read_text())
    sb = json.loads((results_dir / candidate / "summary.json").read_text())
    for set_name in set(sa["sets"]) & set(sb["sets"]):
        a, b = sa["sets"][set_name], sb["sets"][set_name]
        # scoring-relevant content when both runs recorded it, else the whole file
        key = "items_sha256" if "items_sha256" in a and "items_sha256" in b else "file_sha256"
        if a[key] != b[key]:
            raise ValueError(f"{set_name}: runs used different eval items ({key}); not comparable")

    def by_key(run: str) -> dict[tuple, dict[str, dict]]:
        out: dict[tuple, dict[str, dict]] = defaultdict(dict)
        for row in read_jsonl(results_dir / run / "per_item.jsonl"):
            out[(row["set"], row["retriever"], row["variant"])][row["item"]] = row["metrics"]
        return out

    a, b = by_key(baseline), by_key(candidate)
    rows = []
    for key in sorted(set(a) & set(b)):
        items = sorted(set(a[key]) & set(b[key]))
        base = [a[key][i] for i in items]
        cand = [b[key][i] for i in items]
        deltas = {m: paired_delta(cand, base, m, seed) for m in METRICS if m in base[0]}
        rows.append({"set": key[0], "retriever": key[1], "variant": key[2], "n": len(items), "delta": deltas})
    return {"baseline": baseline, "candidate": candidate, "rows": rows}


def render_comparison(cmp: dict[str, Any]) -> str:
    lines = [
        f"# {cmp['candidate']} vs {cmp['baseline']} (paired, candidate - baseline)",
        "",
        "| set | retriever | variant | n | " + " | ".join(f"Δ {m}" for m in METRICS) + " |",
        "|---|---|---|---|" + "---|" * len(METRICS),
    ]
    for r in cmp["rows"]:
        cells = []
        for m in METRICS:
            d = r["delta"].get(m)
            if not d:
                cells.append("—")
                continue
            sig = "**" if d["ci95"][0] > 0 or d["ci95"][1] < 0 else ""
            cells.append(f"{sig}{d['mean']:+.3f}{sig} [{d['ci95'][0]:+.2f}, {d['ci95'][1]:+.2f}]")
        lines.append(
            f"| {r['set']} | {r['retriever']} | {r['variant']} | {r['n']} | " + " | ".join(cells) + " |"
        )
    lines += ["", "Bold: 95% paired-bootstrap CI excludes 0."]
    return "\n".join(lines) + "\n"


def verify_against_reference(
    summary: dict[str, Any], reference: dict[str, Any], tol: float
) -> dict[str, Any]:
    """Compare a run's metric means to a committed reference summary.

    Exact equality holds on the same hardware (runs are deterministic), but float differences
    between MPS / CUDA / CPU can flip near-tied dense ranks, so means are compared within `tol`.
    Eval-set hashes are reported separately: if they differ, the corpus differs (e.g. GitHub
    comments edited after the snapshot) and the numbers aren't expected to match exactly.
    """
    checked, failures, set_hash_mismatch = 0, [], []
    if summary.get("split", "all") != reference.get("split", "all"):
        failures.append(f"split differs: run {summary.get('split')!r}, reference {reference.get('split')!r}")
        return {
            "metrics_checked": 0,
            "tolerance": tol,
            "failures": failures,
            "eval_sets_differ": [],
            "ok": False,
        }
    for set_name, ref_set in reference["sets"].items():
        run_set = summary["sets"].get(set_name)
        if run_set is None:
            failures.append(f"{set_name}: missing from run")
            continue
        if run_set["file_sha256"] != ref_set["file_sha256"]:
            set_hash_mismatch.append(set_name)
        for key, ref_agg in ref_set["results"].items():
            run_agg = run_set["results"].get(key)
            if run_agg is None:
                failures.append(f"{set_name} {key}: missing from run")
                continue
            for metric, ref_val in ref_agg.items():
                if not isinstance(ref_val, dict) or "mean" not in ref_val:
                    continue
                checked += 1
                diff = run_agg[metric]["mean"] - ref_val["mean"]
                if abs(diff) > tol:
                    failures.append(
                        f"{set_name} {key} {metric}: {run_agg[metric]['mean']:.4f} vs {ref_val['mean']:.4f}"
                    )
    return {
        "metrics_checked": checked,
        "tolerance": tol,
        "failures": failures,
        "eval_sets_differ": set_hash_mismatch,
        "ok": not failures,
    }
