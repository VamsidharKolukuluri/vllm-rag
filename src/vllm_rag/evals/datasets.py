"""Eval sets with gold labels derived from the corpus, plus the hand-labelling sheet.

Every item: {id, set, query, gold: {records|paths}, answer, version, exclude, meta}.
A retrieved chunk is relevant if its record id is in gold.records or its docs path is in
gold.paths. `exclude` lists records that must not be retrievable for that query (the
question's own issue), otherwise retrieval just finds the question itself.

Sets and their known biases:
- docs_link (real): issue/discussion questions whose maintainer answer links a docs page.
  Gold = that page (any version), chosen by a human. Bias: skews to pages maintainers link
  most (supported models, installation).
- engine_args_version (synthetic): "What is the default value of `--X` in vLLM V?" for
  flags whose default changed across the pinned versions. Gold = the engine-args record for
  V; answer = the default. Templated and names the flag, so it's lexically easy. What it
  measures is whether the *right version* comes back.
- release_lookup (synthetic): "Which vLLM release included this change: <PR line>?"
  Gold = the release. Lexically easy as well; it checks release notes are retrievable at all.
"""

from __future__ import annotations

import csv
import random
import re
from collections import defaultdict
from itertools import zip_longest
from pathlib import Path
from typing import Any

import yaml

from ..ingest.schema import read_jsonl, write_jsonl
from ..ingest.versions import version_key

DOCS_URL = re.compile(r"https?://docs\.vllm\.ai/(?:en/)?(?P<ver>[^/\s)]+)/(?P<path>[^#?\s)\]>\"']*)")


# ------------------------------------------------------------------ docs_link


def docs_path_resolver(doc_paths: set[str], redirects: dict[str, str]):
    """Map a docs.vllm.ai URL path to a docs/-relative .md path in the corpus.

    Order: exact page -> official mkdocs `redirect_maps` -> unique filename match.
    Returns (path, method) or (None, reason).
    """
    by_name: dict[str, list[str]] = defaultdict(list)
    for p in doc_paths:
        name = p.rsplit("/", 1)[-1]
        by_name[p.rsplit("/", 2)[-2] + ".md" if name == "README.md" and "/" in p else name].append(p)

    def resolve(url_path: str) -> tuple[str | None, str]:
        p = re.sub(r"\.html$", "", url_path.strip("/"))
        cands = [f"{p}.md", f"{p}/README.md", f"{p}/index.md"] if p else ["README.md"]
        for c in cands:
            if c in doc_paths:
                return c, "exact"
        for c in cands:
            if c in redirects and redirects[c] in doc_paths:
                return redirects[c], "redirect"
        name = p.rsplit("/", 1)[-1] + ".md"
        if len(by_name.get(name, [])) == 1:
            return by_name[name][0], "unique_filename"
        return None, "unmapped"

    return resolve


def load_redirects(mkdocs_yaml: str | None) -> dict[str, str]:
    if not mkdocs_yaml:
        return {}

    class Loader(yaml.SafeLoader):
        pass

    # mkdocs.yaml uses !ENV / !!python tags; we only need plain data
    Loader.add_multi_constructor("", lambda loader, suffix, node: None)
    data = yaml.load(mkdocs_yaml, Loader=Loader) or {}
    for plugin in data.get("plugins") or []:
        if isinstance(plugin, dict) and isinstance(plugin.get("redirects"), dict):
            return dict(plugin["redirects"].get("redirect_maps") or {})
    return {}


def build_docs_link(
    threads: list[dict], docs: list[dict], redirects: dict[str, str], max_query_chars: int
) -> tuple[list[dict], dict[str, int]]:
    doc_paths = {d["metadata"]["path"].removeprefix("docs/") for d in docs}
    resolve = docs_path_resolver(doc_paths, redirects)
    items, stats = [], defaultdict(int)
    for rec in threads:
        answer = (rec["metadata"].get("answer") or {}).get("body", "")
        gold, methods = set(), set()
        for m in DOCS_URL.finditer(answer):
            path, method = resolve(m.group("path"))
            stats[f"links_{method}"] += 1
            if path:
                gold.add(f"docs/{path}")
                methods.add(method)
        if not gold:
            continue
        query = f"{rec['title']}\n\n{rec['metadata'].get('question', '')}"[:max_query_chars]
        items.append(
            {
                "id": f"docs_link:{rec['id']}",
                "set": "docs_link",
                "query": query,
                "gold": {"paths": sorted(gold), "records": []},
                "answer": None,
                "version": rec["versions"][0] if rec["versions"] else None,
                "exclude": [rec["id"]],
                "meta": {"source": rec["id"], "mapping": sorted(methods), "url": rec["url"]},
            }
        )
    stats["items"] = len(items)
    return items, dict(sorted(stats.items()))


# --------------------------------------------------------- engine_args_version

_FLAG_SECTION = re.compile(r"(?m)^#### (?P<flags>`--[^\n]+)\n(?P<body>.*?)(?=^#{2,4} |\Z)", re.S)
_DEFAULT = re.compile(r"(?m)^- Default: `(?P<v>[^`\n]*)`")


def engine_arg_defaults(body: str) -> dict[str, str]:
    out = {}
    for m in _FLAG_SECTION.finditer(body):
        flag = re.match(r"`(--[\w-]+)`", m.group("flags"))
        d = _DEFAULT.search(m.group("body"))
        if flag and d:
            out[flag.group(1)] = d.group("v")
    return out


def engine_arg_flags(body: str) -> set[str]:
    return {
        f.group(1) for m in _FLAG_SECTION.finditer(body) if (f := re.match(r"`(--[\w-]+)`", m.group("flags")))
    }


def build_engine_args_version(
    docs: list[dict], rng: random.Random, limit: int | None
) -> tuple[list[dict], dict]:
    """Two strictly version-dependent question types over the engine-args reference:

    - default_changed: "What is the default value of `--X` in vLLM V?" for flags whose
      default differs between pinned versions (one item per version the flag exists in).
    - flag_added: "Which vLLM version added `--X`?" for flags absent from the earliest
      pinned version; the answer is the first pinned version listing it. "Added" is only
      known to pinned-version granularity, so flags already in the earliest pin are skipped.
    """
    pages: dict[str, tuple[str, dict[str, str], set[str]]] = {}
    for d in docs:
        md = d["metadata"]
        if md["path"] == "docs/configuration/engine_args.md" and md.get("generated_reconstructed"):
            for v in d["versions"]:
                pages[v] = (d["id"], engine_arg_defaults(d["body"]), engine_arg_flags(d["body"]))
    versions = sorted(pages, key=version_key)
    all_flags = sorted({f for _, _, fl in pages.values() for f in fl})
    candidates: list[dict] = []
    n_changed = n_added = 0
    for flag in all_flags:
        present = {v: pages[v][1].get(flag) for v in versions if flag in pages[v][2]}
        defaults = {v: d for v, d in present.items() if d is not None}
        if len(set(defaults.values())) >= 2:
            n_changed += 1
            for v, default in defaults.items():
                candidates.append(
                    {
                        "kind": "default_changed",
                        "flag": flag,
                        "version": v,
                        "query": f"What is the default value of `{flag}` in vLLM {v}?",
                        "answer": default,
                        "gold": pages[v][0],
                    }
                )
        first = min(present, key=version_key) if present else None
        if first and first != versions[0]:
            n_added += 1
            candidates.append(
                {
                    "kind": "flag_added",
                    "flag": flag,
                    "version": first,
                    "query": f"Which vLLM version added the `{flag}` engine argument?",
                    "answer": first,
                    "gold": pages[first][0],
                }
            )
    # round-robin across versions so no single release dominates the sample
    per_version: dict[str, list] = defaultdict(list)
    for c in sorted(candidates, key=lambda c: (c["kind"], c["flag"], version_key(c["version"]))):
        per_version[c["version"]].append(c)
    for v in versions:
        rng.shuffle(per_version[v])
    interleaved = [c for group in zip_longest(*(per_version[v] for v in versions)) for c in group if c]
    picked = interleaved[:limit] if limit else interleaved
    items = [
        {
            "id": f"engine_args_version:{c['kind']}:{c['flag']}@{c['version']}",
            "set": "engine_args_version",
            "query": c["query"],
            "gold": {"records": [c["gold"]], "paths": []},
            "answer": c["answer"],
            "version": c["version"],
            "exclude": [],
            "meta": {"flag": c["flag"], "kind": c["kind"]},
        }
        for c in sorted(picked, key=lambda c: (c["kind"], c["flag"], version_key(c["version"])))
    ]
    kinds: dict[str, int] = defaultdict(int)
    for it in items:
        kinds[it["meta"]["kind"]] += 1
    return items, {
        "versions": versions,
        "flags_total": len(all_flags),
        "flags_default_changed": n_changed,
        "flags_added_after_first_pin": n_added,
        "items": len(items),
        "items_by_kind": dict(sorted(kinds.items())),
    }


# ------------------------------------------------------------- release_lookup

_RELEASE_LINE = re.compile(r"^\s*[*-]\s+(?P<text>.+?)\s+\(#(?P<pr>\d+)\)\s*$")


def build_release_lookup(
    releases: list[dict], rng: random.Random, limit: int | None
) -> tuple[list[dict], dict]:
    seen: dict[str, list[tuple[str, str, str]]] = defaultdict(list)
    for r in releases:
        for line in r["body"].splitlines():
            m = _RELEASE_LINE.match(line)
            if m and len(m.group("text")) >= 40:
                key = re.sub(r"\W+", " ", m.group("text").lower()).strip()
                seen[key].append((r["id"], r["versions"][0], m.group("text")))
    unique = [v[0] for v in seen.values() if len({rid for rid, _, _ in v}) == 1]
    unique.sort()
    rng.shuffle(unique)
    picked = unique[:limit] if limit else unique
    items = [
        {
            "id": f"release_lookup:{rid}:{i}",
            "set": "release_lookup",
            "query": f"Which vLLM release included this change: {text}?",
            "gold": {"records": [rid], "paths": []},
            "answer": version,
            "version": version,
            "exclude": [],
            "meta": {},
        }
        for i, (rid, version, text) in enumerate(sorted(picked))
    ]
    return items, {"candidate_lines": len(unique), "items": len(items)}


# --------------------------------------------------------------- label sheet

SHEET_FIELDS = [
    "id",
    "url",
    "stratum",
    "title",
    "question",
    "accepted_answer",
    "answer_role",
    "answer_confidence",
    "linked_prs",
    "detected_version",
    "fixed_in",
    "candidates",  # pooled possible sources, filled by `eval suggest-candidates`
    # to fill in by hand:
    "answerable_y_n",
    "gold_answer",
    "gold_sources",
    "applies_to_versions",
    "notes",
    "labelled_by",  # who filled the labels: a person's handle, or "claude" for model labels
]
LABEL_FIELDS = ("answerable_y_n", "gold_answer", "gold_sources", "applies_to_versions", "notes")
_TOPIC = re.compile(r"^\[(?P<t>[^\]]+)\]")


def _stratum(row: dict) -> str:
    m = _TOPIC.match(row["title"])
    topic = (m.group("t").strip().lower() if m else "untagged").replace(" ", "-")
    topic = topic if topic in {"bug", "usage", "installation", "performance", "feature", "doc"} else "other"
    return f"{topic}|{row['answer_confidence'] or 'na'}|{'ver' if row['detected_version'] else 'nover'}"


def sheet_row(r: dict, stratum: str | None = None) -> dict:
    """One label-sheet row for an eval candidate (labels empty)."""
    ans = r.get("accepted_answer") or {}
    return {
        "id": r["id"],
        "url": r["url"],
        "stratum": stratum if stratum is not None else _stratum(r),
        "title": r["title"],
        "question": (r.get("question") or "")[:3000],
        "accepted_answer": (ans.get("body") or "")[:2000],
        "answer_role": ans.get("role"),
        "answer_confidence": r.get("answer_confidence"),
        "linked_prs": "; ".join(f"#{p['number']} {p['title']}" for p in r.get("linked_prs") or []),
        "detected_version": r.get("detected_version"),
        "fixed_in": ", ".join(r.get("fixed_in") or []),
        "candidates": "",
        "answerable_y_n": "",
        "gold_answer": "",
        "gold_sources": "",
        "applies_to_versions": "",
        "notes": "",
        "labelled_by": "",
    }


def label_sheet_for_ids(
    candidates: list[dict], ids: list[str], strata: dict[str, str] | None = None
) -> list[dict]:
    """The sheet rows for exactly these candidate ids, sorted by id: rebuilds the sheet a set of
    committed labels was made on, instead of re-sampling (which depends on the whole candidate
    pool and so drifts when the corpus is rebuilt). `strata` gives the stratum each row was
    sampled in (committed with the labels); without it the stratum is recomputed. Raises if an
    id is not a candidate."""
    by_id = {c["id"]: c for c in candidates}
    missing = sorted(set(ids) - set(by_id))
    if missing:
        raise ValueError(f"{len(missing)} labelled ids are not eval candidates, e.g. {missing[:5]}")
    strata = strata or {}
    return [sheet_row(by_id[i], strata.get(i) or None) for i in sorted(set(ids))]


def build_label_sheet(candidates: list[dict], size: int, rng: random.Random) -> list[dict]:
    """Stratified sample: topic x answer confidence x has-version, proportional with a floor of 1."""
    strata: dict[str, list[dict]] = defaultdict(list)
    for row in sorted(candidates, key=lambda r: r["id"]):
        if not (row.get("question") or "").strip():
            continue
        strata[_stratum(row)].append(row)
    total = sum(len(v) for v in strata.values())
    # largest-remainder apportionment: exact total, every stratum gets at least one row
    share = {k: size * len(v) / total for k, v in strata.items()}
    quotas = {k: max(1, int(share[k])) for k in strata}
    by_remainder = sorted(strata, key=lambda k: (-(share[k] - int(share[k])), k))
    i = 0
    while sum(quotas.values()) < size and any(quotas[k] < len(strata[k]) for k in strata):
        k = by_remainder[i % len(by_remainder)]
        if quotas[k] < len(strata[k]):
            quotas[k] += 1
        i += 1
    while sum(quotas.values()) > size:  # the floor of 1 can overshoot with many tiny strata
        quotas[max(quotas, key=lambda k: (quotas[k], k))] -= 1
    picked = []
    for key in sorted(strata):
        rows = strata[key][:]
        rng.shuffle(rows)
        picked += [(key, r) for r in rows[: quotas[key]]]
    return [sheet_row(r, key) for key, r in sorted(picked, key=lambda kr: kr[1]["id"])]


def write_label_sheet(rows: list[dict], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=SHEET_FIELDS)
        w.writeheader()
        w.writerows(rows)


def _sheet_has_labels(path: Path) -> bool:
    with path.open(newline="", encoding="utf-8") as f:
        # candidates count too: labels may already refer to them by number (c3)
        return any(
            any((row.get(k) or "").strip() for k in (*LABEL_FIELDS, "candidates"))
            for row in csv.DictReader(f)
        )


# ------------------------------------------------------------------ assemble


def build_eval_sets(
    corpus_dir: Path,
    out_dir: Path,
    seed: int,
    limits: dict[str, int | None],
    max_query_chars: int,
    mkdocs_yaml: str | None,
    label_sheet_size: int,
) -> dict[str, Any]:
    docs = read_jsonl(corpus_dir / "docs.jsonl")
    threads = read_jsonl(corpus_dir / "issues.jsonl") + read_jsonl(corpus_dir / "discussions.jsonl")
    releases = read_jsonl(corpus_dir / "release_notes.jsonl")
    stats: dict[str, Any] = {}
    sets = {}
    sets["docs_link"], stats["docs_link"] = build_docs_link(
        threads, docs, load_redirects(mkdocs_yaml), max_query_chars
    )
    if limits.get("docs_link"):
        sets["docs_link"] = sets["docs_link"][: limits["docs_link"]]
    sets["engine_args_version"], stats["engine_args_version"] = build_engine_args_version(
        docs, random.Random(seed), limits.get("engine_args_version")
    )
    sets["release_lookup"], stats["release_lookup"] = build_release_lookup(
        releases, random.Random(seed), limits.get("release_lookup")
    )
    out_dir.mkdir(parents=True, exist_ok=True)
    for name, items in sets.items():
        write_jsonl(out_dir / f"{name}.jsonl", items)
    sheet = build_label_sheet(
        read_jsonl(corpus_dir / "eval_candidates.jsonl"), label_sheet_size, random.Random(seed)
    )
    sheet_path = out_dir / "label_sheet.csv"
    stats["label_sheet"] = {"rows": len(sheet), "strata": len({r["stratum"] for r in sheet})}
    if sheet_path.exists() and _sheet_has_labels(sheet_path):
        # never overwrite hand labels; the regenerated sheet goes next to it for diffing
        sheet_path = out_dir / "label_sheet.new.csv"
        stats["label_sheet"]["kept_existing_labelled_sheet"] = True
    write_label_sheet(sheet, sheet_path)
    stats["label_sheet"]["path"] = str(sheet_path)
    return stats
