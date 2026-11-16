"""Blind model adjudication of the proposed label fixes (reference/label_fix_proposals.json).

The fixes were proposed after the Sonnet audit (docs/labelling.md). With no vLLM-literate
reviewer available, a third model call decides each one before a human validates it:
`claude-opus-5-5` sees the evidence and two labellings, the current one and the proposed
one, as "A" and "B" in a seeded random order. It isn't told which is which or why the change
was proposed, so it can't simply defer to the proposal. A fix is applied only if it picks
the proposed labelling; UNSURE keeps the current label.
"""

from __future__ import annotations

import logging
import random
import re
from pathlib import Path
from typing import Any

from ..llm import LLM, LLMRequest
from .audit_llm import MAX_SOURCES, excerpt, resolution_text, source_text

SYSTEM_ADJUDICATE = """You decide between two labellings of one item in a question-answering benchmark built from vLLM GitHub issues.

Each item is a real user issue. A labelling has:
- answerable: "y" if the snapshot corpus (vLLM docs at pinned release tags, release notes,
  other resolved issues and discussions) contains what's needed to answer the issue; "n" if
  it doesn't: the fix was never documented, the answer is only in a PR diff, it's a one-off
  environment problem, or the thread never resolved it.
- gold sources (for "y" items): every corpus source a good answer would cite. A gold source
  states the fix, the setting or the limitation; a thread that only reports the same error
  is not gold. For fixed-in-release questions, the release that shipped the fix is gold.
- gold answer: one or two sentences a helpful maintainer would give, faithful to what the
  thread, the linked PRs and the sources show (same fix, same release). Nothing invented.

You get the issue, the maintainers' reply from the thread, the issue's resolution metadata
(the release it was fixed in and the PRs that closed it; PRs are not corpus sources but are
evidence of what the fix was), two labellings A and B that differ in at least one field, and
excerpts of every source either labelling cites. Judge only from this evidence. Pick the
labelling that is more accurate under the rules above. If both are equally defensible or
the evidence can't settle it, say UNSURE.

Reply with exactly two lines:
CHOICE: A | B | UNSURE
REASON: <one or two sentences naming the evidence that decides it>"""

log_ = logging.getLogger(__name__)

_CHOICE = re.compile(r"(?im)^\W*choice\W*?:[\s*_]*(a|b|unsure)\b")
_REASON = re.compile(r"(?im)^\W*reason\W*?:[\s*_]*(.+)$")


def parse_choice(text: str) -> tuple[str, str] | None:
    """(A | B | UNSURE, reason), or None if the reply has no CHOICE line."""
    m = _CHOICE.search(text)
    if not m:
        return None
    r = _REASON.search(text)
    return m.group(1).upper(), (r.group(1).strip() if r else "")


def proposed_first(item_id: str, seed: int) -> bool:
    """Whether the proposed labelling is shown as A (seeded per item, so it replays)."""
    return random.Random(f"{seed}:{item_id}").random() < 0.5


def _tokens(audit_row: dict[str, str]) -> list[str]:
    return [
        line.split("|")[0].strip() for line in audit_row["model_gold_sources"].splitlines() if line.strip()
    ]


def _labelling(name: str, row: dict[str, str]) -> str:
    if row["model_answerable"].strip().lower() == "n":
        # an "n" row may keep a stale gold answer; it isn't scored, so showing it misleads (v1 did)
        return f"Labelling {name}:\n- answerable: n\n- gold sources: (none)\n- gold answer: (not used for unanswerable items)"
    return (
        f"Labelling {name}:\n- answerable: {row['model_answerable']}\n"
        f"- gold sources: {', '.join(_tokens(row)) or '(none)'}\n"
        f"- gold answer: {row['model_gold_answer'] or '(none)'}"
    )


def adjudicate_prompt(
    current: dict[str, str], proposed: dict[str, str], sources: dict[str, dict[str, Any]], seed: int
) -> str:
    a, b = (proposed, current) if proposed_first(current["id"], seed) else (current, proposed)
    query = f"{current['title']} {current['model_gold_answer']} {proposed['model_gold_answer']}"
    cited = list(dict.fromkeys(_tokens(a) + _tokens(b)))
    parts = []
    for tok in cited[: 2 * MAX_SOURCES]:
        rec = sources.get(tok)
        text = excerpt(source_text(rec), query) if rec else "(not found in the corpus snapshot)"
        parts.append(f"### {tok}\n{text}")
    return (
        f"Issue title: {current['title']}\n\nIssue:\n{current['question']}\n\n---\n\n"
        f"Maintainers' reply:\n{current['accepted_answer'] or '(none)'}\n\n---\n\n"
        f"Resolution metadata:\n{resolution_text(sources.get(current['id']))}\n\n---\n\n"
        f"{_labelling('A', a)}\n\n{_labelling('B', b)}\n\n---\n\n"
        f"Cited sources (excerpts):\n\n" + ("\n\n".join(parts) or "(none cited)")
    )


def adjudicate(
    current: dict[str, str],
    proposed: dict[str, str],
    sources: dict[str, dict[str, Any]],
    llm: LLM,
    max_tokens: int,
    seed: int,
) -> dict[str, Any]:
    """One proposal's verdict: decision apply | keep, plus the raw choice and call metadata."""
    req = LLMRequest(
        system=SYSTEM_ADJUDICATE,
        user=adjudicate_prompt(current, proposed, sources, seed),
        max_tokens=max_tokens,
    )
    resp = llm.complete(req)
    parsed = parse_choice(resp.text)
    choice, reason = parsed or ("", "")
    first = proposed_first(current["id"], seed)
    picked = {"A": "proposed" if first else "current", "B": "current" if first else "proposed"}.get(choice)
    return {
        "id": current["id"],
        "proposed_shown_as": "A" if first else "B",
        "choice": choice or None,
        "picked": picked or "unsure",
        "decision": "apply" if picked == "proposed" else "keep",
        "reason": reason,
        "parsed": parsed is not None,
        "raw": resp.text,
        "llm": {
            **llm.identity(),
            "stop_reason": resp.stop_reason,
            "cached": resp.cached,
            "cache_key": llm.key(req) if hasattr(llm, "key") else None,
        },
    }


def run_adjudication(
    cfg: Any, llm: LLM, proposals: list[dict[str, Any]], before: Path | None = None
) -> dict[str, Any]:
    """Adjudicate every proposal with a patch. Writes data/eval/label_fix_adjudication.jsonl,
    label_fix_decisions.json ({id: apply | keep}, the input to revise-labels) and
    label_fix_adjudication_result.json. `before`: the labels the fixes were proposed against
    (export-labels CSV), used as the current side once the sheet itself has been revised."""
    import copy
    import json

    from ..ingest.schema import read_jsonl
    from .audit_llm import load_sources
    from .labels import LABEL_FIELDS, build_audit_sheet, overlay_labels, read_sheet

    sheet = read_sheet(cfg.eval_dir / "label_sheet.csv")
    if before is not None:
        overlay_labels(sheet, read_sheet(before))
    patched = copy.deepcopy(sheet)
    by_id = {r["id"]: r for r in patched}
    todo = [p for p in proposals if p.get("patch")]
    for p in todo:
        bad = set(p["patch"]) - set(LABEL_FIELDS)
        if bad:
            raise ValueError(f"{p['id']}: patch has non-label fields {sorted(bad)}")
        by_id[p["id"]].update(p["patch"])

    questions = {c["id"]: c for c in read_jsonl(cfg.corpus_dir / "eval_candidates.jsonl")}
    titles = {d["metadata"]["path"]: d["title"] for d in read_jsonl(cfg.corpus_dir / "docs.jsonl")}
    for name in ("issues", "discussions", "release_notes"):
        titles |= {r["id"]: r["title"] for r in read_jsonl(cfg.corpus_dir / f"{name}.jsonl")}

    def rows(src: list[dict[str, str]]) -> dict[str, dict[str, str]]:
        ids = {p["id"] for p in todo}
        sub = [r for r in src if r["id"] in ids]
        return {r["id"]: r for r in build_audit_sheet(sub, questions, titles, 10**9, cfg.seed, "claude")}

    cur, prop = rows(sheet), rows(patched)
    for p in todo:
        if p["id"] not in cur:
            raise ValueError(f"{p['id']}: not a model-labelled row of the label sheet")
        # the prompt shows answerable, gold sources and gold answer only; a patch that changes
        # none of them would give identical A and B, and the pick would be a coin flip
        if _labelling("X", cur[p["id"]]) == _labelling("X", prop[p["id"]]):
            raise ValueError(f"{p['id']}: the patch doesn't change what the adjudicator is shown")
    sources = load_sources(cfg.corpus_dir)
    max_tokens = cfg.judge.adjudicate_llm.max_tokens
    log = [adjudicate(cur[p["id"]], prop[p["id"]], sources, llm, max_tokens, cfg.seed) for p in todo]

    (cfg.eval_dir / "label_fix_adjudication.jsonl").write_text("".join(json.dumps(e) + "\n" for e in log))
    decisions = json.dumps({e["id"]: e["decision"] for e in log}, indent=1) + "\n"
    out = cfg.eval_dir / "label_fix_decisions.json"
    if out.exists() and out.read_text() != decisions:  # don't overwrite a reviewer's edits
        out = out.with_suffix(".new.json")
        log_.warning("label_fix_decisions.json differs from this run; wrote %s instead", out.name)
    out.write_text(decisions)
    result = {
        "adjudicator": llm.identity(),
        "kind": "blind model adjudication (not human)",
        "n": len(log),
        "unparsed": sum(not e["parsed"] for e in log),
        "picked": {k: sum(e["picked"] == k for e in log) for k in ("proposed", "current", "unsure")},
        "decisions": {e["id"]: {"picked": e["picked"], "reason": e["reason"]} for e in log},
    }
    (cfg.eval_dir / "label_fix_adjudication_result.json").write_text(json.dumps(result, indent=1) + "\n")
    return result
