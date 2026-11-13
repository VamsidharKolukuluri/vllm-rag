"""Model audit of the model-made labels: a second model checks the audit sample.

This is not the human audit (`eval audit-sample` / `audit-score`), and it doesn't replace
one. The labels were written by Claude labelling agents; the auditor is a different Claude
model (`cfg.judge.audit_llm`) given the labelling guide as its rubric. Shared blind spots
between the two are possible, so the result is reported as a model audit.

The auditor sees the issue, the maintainers' accepted answer, the labels, and excerpts of
each cited source. A long source is cut to the lines that share the most words with the
issue title and the gold answer (the way a reviewer would search a long release note).
It also sees the issue's fixed-in release and closing PRs, as the labellers did.
It fills the same three columns a human reviewer would, so `score_audit` scores both.
"""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any

from ..ingest.schema import read_jsonl
from ..ingest.versions import version_key
from ..llm import LLM, LLMRequest
from .judge import read_csv, write_csv
from .labels import AUDIT_FIELDS, score_audit

MAX_SOURCE_CHARS = 3000
MAX_SOURCES = 4
MAX_PR_CHARS = 1500

SYSTEM_AUDIT = """You audit labels in a question-answering benchmark built from vLLM GitHub issues.

Each item is a real user issue. A labeller decided:
- answerable: "y" if the snapshot corpus (vLLM docs at pinned release tags, release notes,
  other resolved issues and discussions) contains what's needed to answer the issue; "n" if
  it doesn't: the fix was never documented, the answer is only in a PR diff, it's a one-off
  environment problem, or the thread never resolved it.
- gold sources (for "y" items): every corpus source a good answer would cite. A gold source
  states the fix, the setting or the limitation; a thread that only reports the same error
  is not gold. For fixed-in-release questions, the release that shipped the fix is gold.
- gold answer: one or two sentences a helpful maintainer would give.

You get the issue, the maintainers' accepted answer from the thread, the issue's resolution
metadata (the release it was fixed in and the PRs that closed it), the labels, and excerpts
of each cited source. PRs are not corpus sources, but they are evidence of what the fix was.
Check the labels against all of this evidence.

Every field asks whether you AGREE with the labeller, not for your own label:
- AGREE_ANSWERABLE: "y" if you agree with the labeller's answerable call (whether it is "y"
  or "n"), "n" if you think it is wrong. For an "n" label you can't search the corpus; agree
  unless the evidence shows the corpus documents the answer.
- AGREE_SOURCES: for items labelled "y", "y" if the cited sources contain the answer,
  "partial" if some do or they only partly support it, "n" if none do. For "n" items: "na".
- AGREE_ANSWER: "y" if the gold answer faithfully states the resolution shown by the thread,
  the linked PRs and the sources (same fix, same release), "n" if it is wrong or
  unsupported. If there is no gold answer: "na".

Reply with exactly four lines:
AGREE_ANSWERABLE: y | n
AGREE_SOURCES: y | partial | n | na
AGREE_ANSWER: y | n | na
COMMENT: <one sentence; name the problem if you disagree with anything>"""

_FIELD = re.compile(r"(?im)^\W*(?:agree_)?(answerable|sources|answer|comment)\b\W*?:[\s*_]*(.+)$")
_ALLOWED = {
    "answerable": {"y", "n"},
    "sources": {"y", "partial", "n", "na"},
    "answer": {"y", "n", "na"},
}
_WORD = re.compile(r"[a-z0-9_.\-]{4,}")


def parse_audit(text: str) -> dict[str, str] | None:
    got = {k.lower(): v.strip() for k, v in _FIELD.findall(text)}
    out = {}
    for key, allowed in _ALLOWED.items():
        val = got.get(key, "").split()[0].lower().strip("*.,") if got.get(key) else ""
        if val not in allowed:
            return None
        out[key] = val
    out["comment"] = got.get("comment", "")
    return out


def excerpt(body: str, query: str, limit: int = MAX_SOURCE_CHARS) -> str:
    """The whole body if short; else the lines sharing most words with `query`, in order."""
    if len(body) <= limit:
        return body
    words = set(_WORD.findall(query.lower()))
    lines = body.splitlines()
    ranked = sorted(range(len(lines)), key=lambda i: -len(words & set(_WORD.findall(lines[i].lower()))))
    keep, size = set(), 0
    for i in ranked:
        for j in (i - 1, i, i + 1):  # a line of context either side
            if 0 <= j < len(lines) and j not in keep and size + len(lines[j]) < limit:
                keep.add(j)
                size += len(lines[j]) + 1
        if size >= limit * 0.9:
            break
    if not keep:  # every line is longer than the limit
        return body[:limit]
    out, prev = [], -2
    for i in sorted(keep):
        if i != prev + 1:
            out.append("[...]")
        out.append(lines[i])
        prev = i
    return "\n".join(out)


def load_sources(corpus_dir: Path) -> dict[str, dict[str, Any]]:
    """Source token -> record. A docs path maps to its newest version in the snapshot."""
    by_token: dict[str, dict[str, Any]] = {}
    for name in ("issues", "discussions", "release_notes"):
        for r in read_jsonl(corpus_dir / f"{name}.jsonl"):
            by_token[r["id"]] = r
    for r in read_jsonl(corpus_dir / "docs.jsonl"):
        path = r["metadata"]["path"]
        newest = max(version_key(v) for v in r["versions"])  # numeric: 0.32.0 is newer than 0.9.2
        old = by_token.get(path)
        if old is None or newest >= old["_newest"]:
            by_token[path] = {**r, "_newest": newest}
    return by_token


def source_text(record: dict[str, Any]) -> str:
    body = record.get("body") or ""
    answer = (record.get("metadata") or {}).get("answer") or {}
    if isinstance(answer, dict) and answer.get("body"):
        body += f"\n\n[accepted answer in this thread]\n{answer['body']}"
    return body


def resolution_text(issue: dict[str, Any] | None) -> str:
    """Fixed-in release and closing PRs of the audited issue: what the labellers also saw."""
    m = (issue or {}).get("metadata") or {}
    lines = [f"- fixed in: {', '.join(m.get('fixed_in') or []) or '(unknown)'}"]
    lines.append(f"- resolution: {m.get('resolution') or '(unknown)'}")
    for pr in (m.get("linked_prs") or [])[:3]:
        body = (pr.get("body_excerpt") or "").strip()[:MAX_PR_CHARS]
        lines.append(
            f'- PR #{pr.get("number")} "{pr.get("title")}" (shipped in {pr.get("fixed_in") or "unreleased"}):\n{body}'
        )
    return "\n".join(lines)


def audit_prompt(row: dict[str, str], sources: dict[str, dict[str, Any]]) -> str:
    query = f"{row['title']} {row['model_gold_answer']}"
    parts = []
    tokens = [line.split("|")[0].strip() for line in row["model_gold_sources"].splitlines() if line.strip()]
    for tok in tokens[:MAX_SOURCES]:
        rec = sources.get(tok)
        text = excerpt(source_text(rec), query) if rec else "(not found in the corpus snapshot)"
        parts.append(f"### {tok}\n{text}")
    return (
        f"Issue title: {row['title']}\n\nIssue:\n{row['question']}\n\n---\n\n"
        f"Maintainers' accepted answer:\n{row['accepted_answer'] or '(none)'}\n\n---\n\n"
        f"Resolution metadata:\n{resolution_text(sources.get(row['id']))}\n\n---\n\n"
        f"Labels:\n- answerable: {row['model_answerable']}\n"
        f"- gold sources: {', '.join(tokens) or '(none)'}\n"
        f"- gold answer: {row['model_gold_answer'] or '(none)'}\n"
        f"- applies to versions: {row['model_applies_to_versions'] or '(blank)'}\n"
        f"- labeller notes: {row['model_notes'] or '(none)'}\n\n---\n\n"
        f"Cited sources (excerpts):\n\n" + ("\n\n".join(parts) or "(none cited)")
    )


def audit_row(row: dict[str, str], sources: dict[str, dict[str, Any]], llm: LLM, max_tokens: int):
    req = LLMRequest(system=SYSTEM_AUDIT, user=audit_prompt(row, sources), max_tokens=max_tokens)
    resp = llm.complete(req)
    parsed = parse_audit(resp.text)
    filled = dict(row)
    if parsed:
        filled["agree_answerable_y_n"] = parsed["answerable"]
        filled["agree_sources_y_partial_n"] = "" if parsed["sources"] == "na" else parsed["sources"]
        filled["agree_answer_y_n"] = "" if parsed["answer"] == "na" else parsed["answer"]
        filled["reviewer_comment"] = parsed["comment"]
    llm_meta = {
        **llm.identity(),
        "stop_reason": resp.stop_reason,
        "cached": resp.cached,
        "cache_key": llm.key(req) if hasattr(llm, "key") else None,
    }
    return filled, {"id": row["id"], "parsed": parsed is not None, "raw": resp.text, "llm": llm_meta}


def run_audit_llm(
    cfg: Any, llm: LLM, sheet: str = "audit_sheet.csv", out: str = "audit_llm"
) -> dict[str, Any]:
    """Audit a sheet's rows with the model; writes <out>.csv, <out>.jsonl and <out>_result.json."""
    import json

    rows = read_csv(cfg.eval_dir / sheet)
    sources = load_sources(cfg.corpus_dir)
    filled, log = [], []
    for row in rows:
        f, entry = audit_row(row, sources, llm, cfg.judge.audit_llm.max_tokens)
        filled.append(f)
        log.append(entry)
    write_csv(cfg.eval_dir / f"{out}.csv", filled, AUDIT_FIELDS)
    (cfg.eval_dir / f"{out}.jsonl").write_text("".join(json.dumps(e) + "\n" for e in log))
    result = {
        "auditor": llm.identity(),
        "kind": "model audit (not human)",
        "unparsed": sum(not e["parsed"] for e in log),
        **score_audit(filled, cfg.seed),
    }
    # gold answers only feed the metrics on answerable items, so score them there too
    on_y = [r for r in filled if r["model_answerable"].strip().lower() == "y"]
    result["answer_on_answerable"] = score_audit(on_y, cfg.seed)["answer"]
    (cfg.eval_dir / f"{out}_result.json").write_text(json.dumps(result, indent=1) + "\n")
    return result
