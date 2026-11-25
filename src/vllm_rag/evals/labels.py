"""Hand-labelling round trip: pooled candidate sources for the sheet, and import of the labels.

1. `suggest_candidates` fills the sheet's `candidates` column with a *pool* of possible
   sources for each question: the top records from BM25 and from dense retrieval, per source
   (docs / threads / release notes), plus the sources the thread itself links (the release
   that shipped the resolving PR, docs pages linked in the answer; marked `[linked]`).
   It's the TREC pooling approach. Two choices limit how
   much the pool steers the labels toward the system under test:
   - candidates are listed by source and then alphabetically, never by rank;
   - the labeller can cite any source, in or out of the pool.
   The cost: recall is measured against what a human found, so sources that neither
   retriever surfaced and the labeller didn't know about are missing. Say so when reporting.
2. `import_labels` validates the filled sheet and converts it into `labelled.jsonl`,
   an eval set in the same item format as the derived sets. Blank rows aren't labelled yet
   and are skipped, so the set can be imported (and evaluated) while labelling is still
   partway through.

`gold_sources` grammar: tokens separated by `;`, `,` or newlines, each one of
- `c<N>`: candidate N from the row's `candidates` column
- `docs/<path>.md`: a docs page (any version)
- `issue:<n>`, `discussion:<n>`, `release:v<X.Y.Z>`: a corpus record id
- a URL: github.com/vllm-project/vllm/{issues,discussions}/<n>,
  github.com/vllm-project/vllm/releases/tag/<tag>, or docs.vllm.ai/<ver>/<page>
"""

from __future__ import annotations

import csv
import re
from collections.abc import Callable
from pathlib import Path
from typing import Any

from ..ingest.schema import read_jsonl
from .datasets import DOCS_URL, LABEL_FIELDS, SHEET_FIELDS, docs_path_resolver

SOURCE_GROUPS = {
    "docs": frozenset({"docs"}),
    "threads": frozenset({"issue", "discussion"}),
    "release_notes": frozenset({"release_notes"}),
}
_RECORD_SOURCE = {"docs": "docs", "issue": "threads", "discussion": "threads", "release": "release_notes"}
_CANDIDATE_LINE = re.compile(r"^(?P<ref>c\d+) (?P<token>\S+)")
_RECORD_ID = re.compile(r"^(?P<kind>issue|discussion|release):\S+$")
_GH_URL = re.compile(
    r"^https?://github\.com/vllm-project/vllm/(?P<kind>issues|discussions|pull|releases/tag)/(?P<ref>[^/#?\s]+)"
)
# vLLM versions: 0.10.1, 0.9.0.1, 0.6.1.post1, 0.11.0rc2; "0.15.x" = any 0.15 patch release
_VERSION_SPEC = re.compile(
    r"^(?:all|(?:>=|<=|>|<|==)?\d+\.\d+(?:\.(?:\d+|x))?(?:\.\d+)?(?:rc\d+)?(?:\.post\d+)?)$"
)
_YES, _NO = {"y", "yes"}, {"n", "no"}


def read_sheet(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8") as f:
        return [{k: (v or "") for k, v in row.items()} for row in csv.DictReader(f)]


def write_sheet(rows: list[dict[str, Any]], path: Path) -> None:
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=SHEET_FIELDS)
        w.writeheader()
        w.writerows({k: row.get(k, "") for k in SHEET_FIELDS} for row in rows)


def has_labels(row: dict[str, str]) -> bool:
    return any(row.get(k, "").strip() for k in LABEL_FIELDS)


def gold_groups(gold: dict[str, list[str]]) -> frozenset[str]:
    """Source types to search for an item: the union of the groups its gold sources are in."""
    groups = {"docs"} if gold.get("paths") else set()
    groups |= {_RECORD_SOURCE[r.split(":", 1)[0]] for r in gold.get("records", ())}
    return frozenset(t for g in groups for t in SOURCE_GROUPS[g])


# ------------------------------------------------------------------ candidates


def _short(title: str) -> str:
    return " ".join(title.split())[:100]


def linked_sources(question: dict, doc_titles: dict[str, str], release_ids: set[str]):
    """Sources the thread itself points to: the release that shipped the resolving PR, and
    docs pages linked in the accepted answer. A third, retriever-independent pool member."""
    for v in question.get("fixed_in") or []:
        if f"release:v{v}" in release_ids:
            yield "release_notes", f"release:v{v}", f"v{v}"
    answer = (question.get("accepted_answer") or {}).get("body") or ""
    resolve = docs_path_resolver({p.removeprefix("docs/") for p in doc_titles}, {})
    for m in DOCS_URL.finditer(answer):
        path, _ = resolve(m.group("path"))
        if path:
            yield "docs", f"docs/{path}", doc_titles[f"docs/{path}"]


def format_candidates(found: dict[str, dict[str, str]]) -> str:
    """found: group -> {token: title}. Grouped, then alphabetical: no rank information."""
    lines, n = [], 0
    for group in SOURCE_GROUPS:
        for token in sorted(found.get(group, {})):
            n += 1
            title = found[group][token]
            lines.append(f"c{n} {token} | {title}")
    return "\n".join(lines)


def suggest_candidates(cfg, sheet_path: Path, per_retriever: int = 3) -> dict[str, int]:
    """Fill `candidates` for every row without labels. Rows with labels keep theirs, since
    their `c<N>` references point into that exact list."""
    from ..rag.indexes import BM25Index, ChunkStore, DenseIndex
    from ..rag.query import preprocess_query
    from .metrics import collapse_to_records

    rows = read_sheet(sheet_path)
    todo = [r for r in rows if not has_labels(r)]
    if not todo:
        return {"rows": len(rows), "filled": 0, "kept": len(rows)}
    store = ChunkStore.load(cfg.index_dir / "chunks.jsonl")
    bm25 = BM25Index.load(cfg.index_dir / "bm25", store)
    dense = DenseIndex.load(cfg.index_dir / "dense", store, cfg.embedding)
    questions = {c["id"]: c for c in read_jsonl(cfg.corpus_dir / "eval_candidates.jsonl")}
    queries = [
        preprocess_query(
            f"{r['title']}\n\n{questions.get(r['id'], {}).get('question') or r['question']}",
            cfg.retrieval.query_mode,
        )
        for r in todo
    ]
    qvecs = dense.encode_queries(queries)
    depth = cfg.retrieval.candidates
    doc_titles = {c["path"]: c["title"] for c in store.chunks if c["source_type"] == "docs"}
    release_ids = {c["record_id"] for c in store.chunks if c["source_type"] == "release_notes"}
    for row, query, qvec in zip(todo, queries, qvecs, strict=True):
        exclude = {row["id"]}
        found: dict[str, dict[str, str]] = {}
        for group, sources in SOURCE_GROUPS.items():
            mask = store.mask(sources)
            bucket = found.setdefault(group, {})
            for hits in (
                bm25.search(query, depth, exclude, depth, mask),
                dense.search_vector(qvec, depth, exclude, depth, mask),
            ):
                # each retriever contributes its own top-N distinct sources (docs dedup by
                # path across versions), so the pool is the union of the two
                taken: list[str] = []
                for i in collapse_to_records([i for i, _ in hits], store.chunks, depth):
                    c = store.chunks[i]
                    token = c["path"] if group == "docs" else c["record_id"]
                    if token not in taken:
                        taken.append(token)
                        bucket.setdefault(token, _short(c["title"]))
                    if len(taken) == per_retriever:
                        break
        for group, token, title in linked_sources(questions.get(row["id"], {}), doc_titles, release_ids):
            bucket = found.setdefault(group, {})
            bucket[token] = _short(bucket.get(token, title)) + " [linked]"
        row["candidates"] = format_candidates(found)
    write_sheet(rows, sheet_path)
    return {"rows": len(rows), "filled": len(todo), "kept": len(rows) - len(todo)}


# ---------------------------------------------------------------------- import


def parse_sources(
    text: str,
    candidates: dict[str, str],
    doc_paths: set[str],
    record_ids: set[str],
    resolve_docs: Callable[[str], tuple[str | None, str]],
) -> tuple[list[str], list[str], list[str]]:
    """-> (docs paths, record ids, errors)."""
    paths: set[str] = set()
    records: set[str] = set()
    errors: list[str] = []
    for raw in re.split(r"[;,\n]+", text):
        tok = raw.strip()
        if not tok:
            continue
        if re.fullmatch(r"c\d+", tok, re.I):
            if tok.lower() not in candidates:
                errors.append(f"{tok}: no such candidate in this row")
                continue
            tok = candidates[tok.lower()]
        elif m := _GH_URL.match(tok):
            kind = m.group("kind")
            if kind == "pull":
                errors.append(f"{tok}: PRs aren't in the corpus; cite the release or issue instead")
                continue
            tok = {"issues": "issue", "discussions": "discussion", "releases/tag": "release"}[kind]
            tok = f"{tok}:{m.group('ref')}"
        elif m := DOCS_URL.match(tok):
            path, how = resolve_docs(m.group("path"))
            if not path:
                errors.append(f"{tok}: docs URL doesn't map to a page in the corpus ({how})")
                continue
            tok = f"docs/{path}"
        if tok.startswith("docs/"):
            if tok in doc_paths:
                paths.add(tok)
            else:
                errors.append(f"{tok}: no such docs page")
        elif _RECORD_ID.match(tok):
            if tok in record_ids:
                records.add(tok)
            else:
                errors.append(f"{tok}: no such record in the corpus")
        else:
            errors.append(f"{tok!r}: not a candidate, docs path, record id or known URL")
    return sorted(paths), sorted(records), errors


def parse_versions(text: str) -> tuple[list[str], list[str]]:
    specs = [s.strip().removeprefix("v") for s in re.split(r"[;,\s]+", text) if s.strip()]
    bad = [s for s in specs if not _VERSION_SPEC.match(s)]
    return specs, [f"applies_to_versions: can't parse {s!r} (use e.g. 0.30.0, >=0.29.0 or all)" for s in bad]


def import_labels(
    rows: list[dict[str, str]],
    questions: dict[str, dict],
    doc_paths: set[str],
    record_ids: set[str],
    resolve_docs: Callable[[str], tuple[str | None, str]],
    max_query_chars: int,
) -> tuple[list[dict], dict[str, Any]]:
    items, errors = [], {}
    report = {"rows": len(rows), "unlabelled": 0, "answerable": 0, "unanswerable": 0}
    for row in rows:
        if not has_labels(row):
            report["unlabelled"] += 1
            continue
        row_errors = []
        flag = row["answerable_y_n"].strip().lower()
        if flag not in _YES | _NO:
            row_errors.append(f"answerable_y_n must be y or n, got {row['answerable_y_n']!r}")
        candidates = {
            m.group("ref"): m.group("token")
            for line in row.get("candidates", "").splitlines()
            if (m := _CANDIDATE_LINE.match(line))
        }
        paths, records, src_errors = parse_sources(
            row["gold_sources"], candidates, doc_paths, record_ids, resolve_docs
        )
        row_errors += src_errors
        versions, ver_errors = parse_versions(row["applies_to_versions"])
        row_errors += ver_errors
        if flag in _YES and not (paths or records or src_errors):
            row_errors.append("answerable rows need at least one gold source")
        if flag in _NO and (paths or records):
            row_errors.append("unanswerable rows shouldn't cite gold sources")
        q = questions.get(row["id"])
        if q is None:
            row_errors.append("id not in eval_candidates.jsonl")
        if row_errors:
            errors[row["id"]] = row_errors
            continue
        answerable = flag in _YES
        report["answerable" if answerable else "unanswerable"] += 1
        items.append(
            {
                "id": f"labelled:{row['id']}",
                "set": "labelled",
                "query": f"{q['title']}\n\n{q.get('question') or ''}"[:max_query_chars],
                "gold": {"paths": paths, "records": records},
                "answerable": answerable,
                "answer": row["gold_answer"].strip() or None,
                "version": q.get("detected_version"),
                "applies_to_versions": versions,
                "exclude": [row["id"]],
                "meta": {
                    "source": row["id"],
                    "url": row["url"],
                    "stratum": row["stratum"],
                    "notes": row["notes"].strip() or None,
                    "labelled_by": row.get("labelled_by", "").strip() or "human",
                },
            }
        )
    report["errors"] = len(errors)
    return sorted(items, key=lambda it: it["id"]), {"report": report, "errors": errors}


# ----------------------------------------------------------------------- audit

AUDIT_FIELDS = [
    "id",
    "url",
    "title",
    "question",
    "accepted_answer",
    "model_answerable",
    "model_gold_sources",
    "model_gold_answer",
    "model_applies_to_versions",
    "model_notes",
    # to fill in by the reviewer:
    "agree_answerable_y_n",
    "agree_sources_y_partial_n",
    "agree_answer_y_n",
    "reviewer_comment",
]
AUDIT_INPUTS = ("agree_answerable_y_n", "agree_sources_y_partial_n", "agree_answer_y_n")
_AGREE = {"y": 1.0, "yes": 1.0, "partial": 0.5, "p": 0.5, "n": 0.0, "no": 0.0}


def build_audit_sheet(
    rows: list[dict[str, str]],
    questions: dict[str, dict],
    titles: dict[str, str],
    n: int,
    seed: int,
    labeller: str,
) -> list[dict[str, str]]:
    """A seeded random sample of rows labelled by `labeller`, for a human to agree/disagree with."""
    import random

    pool = sorted(
        (r for r in rows if r.get("labelled_by") == labeller and has_labels(r)), key=lambda r: r["id"]
    )
    picked = sorted(random.Random(seed).sample(pool, min(n, len(pool))), key=lambda r: r["id"])
    out = []
    for r in picked:
        q = questions.get(r["id"], {})
        sources = [t.strip() for t in re.split(r"[;,\n]+", r["gold_sources"]) if t.strip()]
        out.append(
            {
                "id": r["id"],
                "url": r["url"],
                "title": r["title"],
                "question": (q.get("question") or r["question"])[:2000],
                "accepted_answer": ((q.get("accepted_answer") or {}).get("body") or r["accepted_answer"])[
                    :2000
                ],
                "model_answerable": r["answerable_y_n"],
                "model_gold_sources": "\n".join(f"{s} | {titles.get(s, '?')}" for s in sources),
                "model_gold_answer": r["gold_answer"],
                "model_applies_to_versions": r["applies_to_versions"],
                "model_notes": r["notes"],
                **dict.fromkeys(AUDIT_INPUTS, ""),
                "reviewer_comment": "",
            }
        )
    return out


def score_audit(rows: list[dict[str, str]], seed: int) -> dict[str, Any]:
    """Agreement rate (mean of y=1 / partial=0.5 / n=0) with a bootstrap 95% CI, per audited aspect."""
    from statistics import mean

    from .metrics import bootstrap_ci

    out: dict[str, Any] = {"rows": len(rows)}
    for col in AUDIT_INPUTS:
        vals = [_AGREE[v] for r in rows if (v := r.get(col, "").strip().lower()) in _AGREE]
        if col == "agree_sources_y_partial_n":  # only meaningful where the model cited sources
            vals = [
                _AGREE[r[col].strip().lower()]
                for r in rows
                if r.get("model_gold_sources") and r.get(col, "").strip().lower() in _AGREE
            ]
        lo, hi = bootstrap_ci(vals, seed)
        out[col.removeprefix("agree_").split("_")[0]] = (
            {"n": len(vals), "agreement": round(mean(vals), 3), "ci95": [round(lo, 3), round(hi, 3)]}
            if vals
            else {"n": 0}
        )
    return out


# ------------------------------------------------------- portable label files

# `stratum` is the sampling stratum the row was drawn in: provenance kept with the labels, since
# it can't be recomputed after a corpus rebuild changes a candidate's detected version
EXPORT_FIELDS = ["id", *LABEL_FIELDS, "labelled_by", "stratum"]


def _candidate_map(row: dict[str, str]) -> dict[str, str]:
    return {
        m.group("ref"): m.group("token")
        for line in row.get("candidates", "").splitlines()
        if (m := _CANDIDATE_LINE.match(line))
    }


def export_labels(rows: list[dict[str, str]]) -> list[dict[str, str]]:
    """Labels only (no question text), with `c<N>` refs resolved to real tokens, so the file
    is portable across candidate lists and can be committed."""
    out = []
    for row in rows:
        if not has_labels(row):
            continue
        cands = _candidate_map(row)
        toks = [t.strip() for t in re.split(r"[;,\n]+", row["gold_sources"]) if t.strip()]
        out.append(
            {
                **{k: row.get(k, "") for k in EXPORT_FIELDS},
                "gold_sources": "; ".join(cands.get(t.lower(), t) for t in toks),
            }
        )
    return sorted(out, key=lambda r: r["id"])


def apply_labels(
    rows: list[dict[str, str]], labels: list[dict[str, str]], labelled_by: str | None = None
) -> dict[str, Any]:
    """Merge label rows into the sheet by id. Rows that already carry different labels are
    left alone and reported, never overwritten."""
    by_id = {r["id"]: r for r in rows}
    applied, unchanged, conflicts, unknown = 0, 0, [], []
    for lab in labels:
        row = by_id.get(lab["id"])
        if row is None:
            unknown.append(lab["id"])
            continue
        new = {k: str(lab.get(k) or "") for k in LABEL_FIELDS}
        new["labelled_by"] = labelled_by or str(lab.get("labelled_by") or "")
        if has_labels(row):
            same = all(row.get(k, "").strip() == new[k].strip() for k in LABEL_FIELDS)
            unchanged += same
            if not same:
                conflicts.append(lab["id"])
            continue
        row.update(new)
        applied += 1
    return {"applied": applied, "unchanged": unchanged, "conflicts": conflicts, "unknown_ids": unknown}


def overlay_labels(rows: list[dict[str, str]], labels: list[dict[str, str]]) -> None:
    """Replace the label fields of `rows` with those in `labels` (by id), in place. Used to
    rebuild the sheet as it was before revise-labels, so earlier model audits replay."""
    by_id = {r["id"]: r for r in labels}
    for r in rows:
        if r["id"] in by_id:
            r.update({k: by_id[r["id"]].get(k, "") for k in (*LABEL_FIELDS, "labelled_by")})


def revise_labels(
    rows: list[dict[str, str]], proposals: list[dict[str, Any]], decisions: dict[str, str], reviewer: str
) -> dict[str, Any]:
    """Apply the label fixes a reviewer approved. Unlike apply_labels this overwrites, but only
    the fields in each approved proposal's `patch`, and it notes the revision in `notes`.
    `decisions` maps id -> apply | keep | unsure; only "apply" changes a row."""
    by_id = {r["id"]: r for r in rows}
    applied, skipped, unknown = [], [], []
    for prop in proposals:
        row = by_id.get(prop["id"])
        if row is None:
            unknown.append(prop["id"])
            continue
        if decisions.get(prop["id"]) != "apply" or not prop.get("patch"):
            skipped.append(prop["id"])
            continue
        for field, value in prop["patch"].items():
            if field not in LABEL_FIELDS:
                raise ValueError(f"{prop['id']}: can't patch {field!r}")
            row[field] = value
        note = f"[revised after model audit, approved by {reviewer}: {prop['kind']}]"
        row["notes"] = f"{row.get('notes', '').strip()} {note}".strip()
        applied.append(prop["id"])
    return {"applied": applied, "skipped": skipped, "unknown_ids": unknown}
