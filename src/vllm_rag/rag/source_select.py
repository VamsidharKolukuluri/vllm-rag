"""LLM source selection: pick the answer's sources from a deeper retrieval pool.

The default answer config takes the top 3 docs pages, 3 threads and 2 releases. A gold source
is among those 8 for 52% of answerable questions, but among the top 10 of some list for 76%
and the top 30 for 90% (docs/experiments.md, ANS-7). Not the Phase 2 cross-encoder (rerank.py). So the selector shows a model a deeper
pool (`answer.llm_rerank.pool` per list), with a short excerpt of each candidate, and asks
for the ones most likely to hold the resolution. The context size stays the same: the
selection is topped up to the default source count from the default picks taken from the
same deep lists, so it always shows sum(sources_per_list) sources. The plain default can
show fewer (29 of 250 items get 7, too few distinct docs pages in the top 10 records); the
size-matched control is `answer.fill_from_pool_depth` (ANS-8b).
"""

from __future__ import annotations

import re
from typing import Any

from ..evals.audit_llm import excerpt
from ..llm import LLM, LLMRequest

MAX_QUESTION_CHARS = 3000

SYSTEM_SELECT = """You pick sources for answering a vLLM user question.

The question is a real GitHub issue. The candidates come from vLLM's docs, its release notes
and other resolved issues and discussions; each shows an excerpt. Pick the candidates most
likely to resolve the user's problem: the release-note entry for the fix, the docs section
on the exact setting or limitation, or a resolved thread with the same problem and its fix.
A candidate that only mentions the same model, error or feature without the resolution is
not useful. Order them from most to least useful.

Reply with one line:
SELECTED: <candidate numbers, comma-separated, best first>
or, if none of them helps:
SELECTED: none"""

_SELECTED = re.compile(r"(?im)^\W*selected\W*:\s*(.+)$")


def parse_selection(text: str, n_candidates: int) -> list[int] | None:
    """1-based candidate numbers in order, deduped and in range; [] for none; None if unparsed."""
    m = _SELECTED.search(text or "")
    if not m:
        return None
    if m.group(1).strip().lower().startswith("none"):
        return []
    out: list[int] = []
    for tok in re.findall(r"\d+", m.group(1)):
        k = int(tok)
        if 1 <= k <= n_candidates and k not in out:
            out.append(k)
    return out


def candidate_block(
    k: int,
    chunk: dict[str, Any],
    query: str,
    snippet_chars: int,
    fixed_in: list[str],
    text: str | None = None,
) -> str:
    kind = {"docs": "docs", "release_notes": "release notes"}.get(chunk["source_type"], "thread")
    head = f"[{k}] ({kind}) {chunk['title']}"
    if chunk["source_type"] == "docs" and chunk.get("versions"):
        head += f" — docs for {chunk['versions'][0]}–{chunk['versions'][-1]}"
    if fixed_in:
        head += f" — fixed in {', '.join(fixed_in)}"
    return f"{head}\n{excerpt(chunk['text'] if text is None else text, query, snippet_chars)}"


def select_prompt(question: str, version: str | None, blocks: list[str]) -> str:
    return (
        f"User's vLLM version: {version or '(not stated)'}\n\n"
        f"Question:\n{question.strip()[:MAX_QUESTION_CHARS]}\n\n---\n\nCandidates:\n\n" + "\n\n".join(blocks)
    )


def select_sources(
    question: str,
    version: str | None,
    pool: list[int],
    chunks: list[dict[str, Any]],
    fixed_in: Any,
    llm: LLM,
    max_tokens: int,
    snippet_chars: int,
    text_of: Any = None,
) -> tuple[list[int], dict[str, Any]]:
    """Chunk indices from `pool` the model selected, best first, and the call's metadata."""
    blocks = [
        candidate_block(
            k,
            chunks[i],
            question,
            snippet_chars,
            fixed_in(chunks[i]["record_id"]),
            text_of(i) if text_of else None,
        )
        for k, i in enumerate(pool, start=1)
    ]
    req = LLMRequest(
        system=SYSTEM_SELECT, user=select_prompt(question, version, blocks), max_tokens=max_tokens
    )
    resp = llm.complete(req)
    picked = parse_selection(resp.text, len(pool))
    meta = {
        **llm.identity(),
        "pool": len(pool),
        "selected": picked,
        "parsed": picked is not None,
        "stop_reason": resp.stop_reason,
        "cached": resp.cached,
        "cache_key": llm.key(req) if hasattr(llm, "key") else None,
    }
    return [pool[k - 1] for k in (picked or [])], meta
