"""LLM judge: is an answer correct against the maintainers' resolution (the gold answer)?

Fixed before any judge output was seen (docs/experiments.md, "Answer correctness"):
- Only answerable items are judged. An answer that abstained on one scores 0 without a judge
  call; unanswerable items get no score (abstention metrics cover them).
- Three verdicts, scored correct = 1, partial = 0.5, incorrect = 0 (`judge_score`).
- The judge sees the question, the gold answer and the model's answer, not the sources: it
  grades whether the answer resolves the problem the way the maintainers did, not whether it
  is faithful to its context (citation metrics cover that).
- The judge's scores are reported only if its agreement with human grades on a blind,
  seeded sample reaches Cohen's kappa >= 0.6 (KAPPA_BAR). Below that, the metric is dropped.
"""

from __future__ import annotations

import csv
import random
import re
from collections import Counter
from pathlib import Path
from typing import Any

from ..llm import LLM, LLMRequest

VERDICTS = {"correct": 1.0, "partial": 0.5, "incorrect": 0.0}
KAPPA_BAR = 0.6
MAX_QUESTION_CHARS = 3000

SYSTEM_JUDGE = """You grade answers to questions about vLLM, the LLM inference and serving engine.

You get a user's question, the reference answer (how the vLLM maintainers resolved it) and a
candidate answer. Decide whether the candidate would resolve the user's problem the way the
reference does.

- correct: gives the same resolution as the reference, or an equivalent one: the same fix,
  setting, workaround or explanation, and the same release when the reference names one.
  Extra detail is fine if it doesn't contradict the reference.
- partial: points in the right direction but misses or gets wrong a key part, e.g. the right
  cause without the fix, the right fix with a wrong or missing release, or the right answer
  buried among wrong alternatives.
- incorrect: a different resolution, one that contradicts the reference, or nothing that
  would help.

Judge only against the reference. Don't reward length, confidence or citations.

Reply with exactly two lines:
VERDICT: correct | partial | incorrect
REASON: <one sentence>"""

_VERDICT = re.compile(r"(?im)^\W*verdict\W*\s*(correct|partial|incorrect)\b")


def judge_prompt(question: str, reference: str, answer: str) -> str:
    return (
        f"Question:\n{question.strip()[:MAX_QUESTION_CHARS]}\n\n---\n\n"
        f"Reference answer:\n{reference.strip()}\n\n---\n\n"
        f"Candidate answer:\n{answer.strip()}"
    )


def parse_verdict(text: str) -> str | None:
    m = _VERDICT.search(text or "")
    return m.group(1).lower() if m else None


def judge_item(item: dict[str, Any], row: dict[str, Any], llm: LLM, max_tokens: int) -> dict[str, Any]:
    """Verdict for one answer-eval row. `item` is the labelled item, `row` the per_item row."""
    if not item["answerable"]:
        return {"id": row["id"], "verdict": None, "score": None}
    if row["abstained"]:
        return {"id": row["id"], "verdict": "abstained", "score": 0.0}
    req = LLMRequest(
        system=SYSTEM_JUDGE,
        user=judge_prompt(item["query"], item.get("answer") or "", row["answer"]),
        max_tokens=max_tokens,
    )
    resp = llm.complete(req)
    verdict = parse_verdict(resp.text)
    return {
        "id": row["id"],
        "verdict": verdict,
        "score": VERDICTS.get(verdict) if verdict else None,
        "reason": resp.text.strip(),
        "llm": {
            **llm.identity(),
            "stop_reason": resp.stop_reason,
            "cached": resp.cached,
            "cache_key": llm.key(req) if hasattr(llm, "key") else None,
        },
    }


# ------------------------------------------------------------ human calibration

SHEET_FIELDS = ["id", "question", "reference_answer", "candidate_answer", "human_verdict", "comment"]


def build_judge_sheet(
    items: dict[str, dict[str, Any]], rows: list[dict[str, Any]], n: int, seed: int
) -> list[dict[str, str]]:
    """A seeded sample of answered, answerable rows for a human to grade blind (no judge output)."""
    pool = sorted(
        (r for r in rows if items[r["id"]]["answerable"] and not r["abstained"]), key=lambda r: r["id"]
    )
    picked = sorted(random.Random(seed).sample(pool, min(n, len(pool))), key=lambda r: r["id"])
    return [
        {
            "id": r["id"],
            "question": items[r["id"]]["query"][:MAX_QUESTION_CHARS],
            "reference_answer": items[r["id"]].get("answer") or "",
            "candidate_answer": r["answer"],
            "human_verdict": "",
            "comment": "",
        }
        for r in picked
    ]


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(newline="") as f:
        return list(csv.DictReader(f))


def write_csv(path: Path, rows: list[dict[str, str]], fields: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)


def cohen_kappa(a: list[str], b: list[str], labels: list[str], weighted: bool = False) -> float:
    """Cohen's kappa between two raters; `weighted` uses linear weights over the label order."""
    n, k = len(a), len(labels)
    if n == 0:
        return float("nan")
    idx = {lab: i for i, lab in enumerate(labels)}
    w = [[abs(i - j) / (k - 1) if weighted else float(i != j) for j in range(k)] for i in range(k)]
    obs = sum(w[idx[x]][idx[y]] for x, y in zip(a, b, strict=True)) / n
    pa, pb = Counter(a), Counter(b)
    exp = sum(w[i][j] * pa[li] * pb[lj] for i, li in enumerate(labels) for j, lj in enumerate(labels)) / n**2
    return 1.0 if exp == 0 else 1 - obs / exp


def judge_agreement(
    sheet: list[dict[str, str]], verdicts: dict[str, str | None], seed: int
) -> dict[str, Any]:
    """Agreement between human grades and the judge on the graded rows, with a bootstrap CI on kappa."""
    labels = ["incorrect", "partial", "correct"]
    pairs = [
        (h, verdicts[r["id"]])
        for r in sheet
        if (h := r.get("human_verdict", "").strip().lower()) in labels and verdicts.get(r["id"]) in labels
    ]
    if not pairs:
        return {"n": 0, "trusted": False}
    hum, jud = [p[0] for p in pairs], [p[1] for p in pairs]
    rng = random.Random(seed)
    boots = []
    for _ in range(2000):
        s = [pairs[rng.randrange(len(pairs))] for _ in pairs]
        kv = cohen_kappa([x for x, _ in s], [y for _, y in s], labels)
        if kv == kv:  # drop NaN
            boots.append(kv)
    boots.sort()
    kappa = cohen_kappa(hum, jud, labels)
    return {
        "n": len(pairs),
        "exact_agreement": round(sum(x == y for x, y in pairs) / len(pairs), 3),
        "kappa": round(kappa, 3),
        "kappa_ci95": [
            round(boots[int(0.025 * len(boots))], 3),
            round(boots[int(0.975 * len(boots)) - 1], 3),
        ],
        "kappa_linear_weighted": round(cohen_kappa(hum, jud, labels, weighted=True), 3),
        "confusion_human_by_judge": {h: dict(Counter(j for x, j in pairs if x == h)) for h in labels},
        "kappa_bar": KAPPA_BAR,
        "trusted": kappa >= KAPPA_BAR,
    }


def run_judge(cfg, llm: LLM, name: str) -> dict[str, Any]:
    """Judge every row of answer run `name`: writes judge.jsonl, adds `judge_score` to
    per_item.jsonl and re-writes the run's summary with the judge's identity."""
    import json

    from ..ingest.schema import read_jsonl, write_jsonl
    from .answers import render_answer_summary, summarize

    run_dir = cfg.eval_dir / "answers" / name
    items = {it["id"]: it for it in read_jsonl(cfg.eval_dir / "labelled.jsonl")}
    rows = read_jsonl(run_dir / "per_item.jsonl")
    judged = [judge_item(items[r["id"]], r, llm, cfg.judge.llm.max_tokens) for r in rows]
    for r, j in zip(rows, judged, strict=True):
        r["metrics"]["judge_score"] = j["score"]
    write_jsonl(run_dir / "judge.jsonl", judged)
    write_jsonl(run_dir / "per_item.jsonl", rows)
    summary = json.loads((run_dir / "summary.json").read_text())
    summary["judge"] = {
        "llm": llm.identity(),
        "verdicts": dict(Counter(str(j["verdict"]) for j in judged if j["verdict"] is not None)),
        "unparsed": sum(1 for j in judged if j.get("reason") is not None and j["verdict"] is None),
    }
    summary["results"] = {**summary["results"], **summarize(rows, cfg.seed)}
    (run_dir / "summary.json").write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n")
    (run_dir / "summary.md").write_text(render_answer_summary(summary))
    return summary
