"""Corpus records -> retrieval chunks, sized in embedding-model tokens.

Sizes are measured with the embedding model's own tokenizer, not characters: this corpus
averages ~2.8-3.2 chars/token (code, logs, flags), so a 1800-char budget put ~50% of chunks
past bge's 512-token limit, silently truncating them for dense retrieval.

Strategy per source:
- docs / release notes: split on headings (#..####). Every heading section is its own chunk
  (the engine-args page becomes ~one chunk per flag); sections under `min_tokens` merge
  forward with their heading kept in bold; oversize sections are packed by paragraph, with
  fenced code blocks kept whole where they fit. Each chunk starts with a breadcrumb
  "Page title > Heading > Subheading" so it carries context the section alone lacks.
- issues / discussions: one "QA card" (title, reported version, question, accepted or
  maintainer answer, resolving PRs and the release they shipped in), then the rendered
  thread packed into chunks (capped per record). Cards answer questions; thread chunks keep
  workarounds and error messages findable.
"""

from __future__ import annotations

import re
from collections.abc import Callable, Iterator
from dataclasses import asdict, dataclass
from typing import Any

from ..ingest.noise import split_fences
from .config import ChunkingConfig

TokenCounter = Callable[[str], int]
_HEADING = re.compile(r"^(#{1,4})[ \t]+(.+?)[ \t]*#*[ \t]*$")


@dataclass
class Chunk:
    chunk_id: str
    record_id: str
    source_type: str
    kind: str  # section | qa | thread
    title: str
    heading: str
    text: str
    n_tokens: int
    versions: list[str]
    url: str
    path: str | None
    answer_confidence: str | None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def hf_token_counter(model: str, revision: str) -> TokenCounter:
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(model, revision=revision)

    def count(text: str) -> int:
        # includes [CLS]/[SEP]; no truncation so oversize text is measured, not hidden
        return len(tok(text, add_special_tokens=True, truncation=False)["input_ids"])

    return count


# ------------------------------------------------------------------ text splitting


def split_blocks(md: str) -> list[str]:
    """Paragraphs, with each fenced code block as one block."""
    blocks: list[str] = []
    for is_code, lines in split_fences(md):
        if is_code:
            blocks.append("\n".join(lines))
        else:
            blocks += [b.strip("\n") for b in re.split(r"\n[ \t]*\n", "\n".join(lines)) if b.strip()]
    return blocks


def pack(blocks: list[str], limit: int, ntok: TokenCounter) -> list[str]:
    """Greedily pack blocks into pieces of <= limit tokens; oversize blocks split by line.

    Token counts of joined blocks are taken as the sum of the parts (subword tokenizers
    don't merge across the blank line), then each piece is re-measured exactly.
    """
    pieces: list[str] = []
    cur, cur_n = "", 0
    for block in blocks:
        for part in _split_oversize(block, limit, ntok):
            n = ntok(part)
            if cur and cur_n + n <= limit:
                cur, cur_n = f"{cur}\n\n{part}", cur_n + n
            else:
                if cur:
                    pieces.append(cur)
                cur, cur_n = part, n
    if cur:
        pieces.append(cur)
    out: list[str] = []
    for p in pieces:  # exact re-check; additive estimate can be off by a token or two
        out += [p] if ntok(p) <= limit else _split_oversize(p, limit, ntok)
    return out


def _split_oversize(block: str, limit: int, ntok: TokenCounter) -> list[str]:
    if ntok(block) <= limit:
        return [block]
    parts: list[str] = []
    cur = ""
    for line in block.split("\n"):
        for seg in _split_line(line, limit, ntok):
            candidate = f"{cur}\n{seg}" if cur else seg
            if ntok(candidate) <= limit:
                cur = candidate
            else:
                if cur:
                    parts.append(cur)
                cur = seg
    if cur:
        parts.append(cur)
    return parts


def _split_line(line: str, limit: int, ntok: TokenCounter) -> list[str]:
    """A single line over the limit (minified JSON, base64, huge log line): cut by chars."""
    if ntok(line) <= limit:
        return [line]
    out = []
    step = max(16, limit * 2)  # >= ~2 chars/token: each slice is then re-checked
    while line:
        piece = line[:step]
        while ntok(piece) > limit and len(piece) > 16:
            piece = piece[: int(len(piece) * 0.8)]
        out.append(piece)
        line = line[len(piece) :]
    return out


def clip_tokens(text: str, limit: int, ntok: TokenCounter) -> str:
    if ntok(text) <= limit:
        return text
    lo, hi = 0, len(text)
    while lo < hi:  # longest prefix that fits, with room for the ellipsis
        mid = (lo + hi + 1) // 2
        if ntok(text[:mid] + "…") <= limit:
            lo = mid
        else:
            hi = mid - 1
    return text[:lo].rstrip() + "…"


def sections(md: str) -> list[tuple[list[str], str]]:
    """(heading breadcrumb, content) per heading section; headings inside code ignored."""
    out: list[tuple[list[str], str]] = []
    stack: list[tuple[int, str]] = []
    buf: list[str] = []

    def flush() -> None:
        text = "\n".join(buf).strip()
        if text:
            out.append(([h for _, h in stack], text))
        buf.clear()

    for is_code, lines in split_fences(md):
        if is_code:
            buf.extend(lines)
            continue
        for line in lines:
            m = _HEADING.match(line)
            if m:
                flush()
                level = len(m.group(1))
                stack = [(lvl, h) for lvl, h in stack if lvl < level] + [(level, m.group(2).strip("` "))]
            else:
                buf.append(line)
    flush()
    return out


# ------------------------------------------------------------------ per source


def _base(rec: dict[str, Any]) -> dict[str, Any]:
    md = rec["metadata"]
    return {
        "record_id": rec["id"],
        "source_type": rec["source_type"],
        "title": rec["title"],
        "versions": rec["versions"],
        "url": rec["url"],
        "path": md.get("path"),
        "answer_confidence": md.get("answer_confidence"),
    }


def chunk_sectioned(
    rec: dict[str, Any], cfg: ChunkingConfig, ntok: TokenCounter
) -> Iterator[tuple[str, str, str]]:
    """(kind, heading, text) for docs and release notes."""
    carry = ""

    def emit(heading: str, content: str) -> Iterator[tuple[str, str, str]]:
        budget = cfg.max_tokens - ntok(heading)
        for piece in pack(split_blocks(content), budget, ntok):
            yield "section", heading, f"{heading}\n\n{piece}"

    for crumbs, content in sections(rec["body"]):
        crumbs = [c for c in crumbs if c != rec["title"]]  # the H1 is the page title
        heading = " > ".join([rec["title"], *crumbs])
        if carry:
            content = f"{carry}\n\n{content}"
            carry = ""
        if ntok(content) < cfg.min_tokens:
            carry = (f"**{crumbs[-1]}**\n\n" if crumbs else "") + content
            continue
        yield from emit(heading, content)
    if carry:
        yield from emit(rec["title"], carry)


def qa_card(rec: dict[str, Any], cfg: ChunkingConfig, ntok: TokenCounter) -> str:
    md = rec["metadata"]
    tail: list[str] = []
    answer = md.get("answer")
    if answer:
        tail.append(f"Answer ({answer['role']}):\n{clip_tokens(answer['body'], cfg.qa_answer_tokens, ntok)}")
    prs = md.get("linked_prs") or []
    if prs:
        lines = []
        for pr in prs[:3]:
            shipped = f" (released in v{pr['fixed_in']})" if pr.get("fixed_in") else ""
            lines.append(f"- Fixed by #{pr['number']}: {pr['title']}{shipped}")
        tail.append("Resolution:\n" + "\n".join(lines))
    versions = f"Reported on vLLM {', '.join(rec['versions'])}\n\n" if rec["versions"] else ""
    head = f"{rec['title']}\n\n{versions}Question:\n"
    tail_text = "\n\n" + "\n\n".join(tail) if tail else ""
    room = max(32, cfg.max_tokens - ntok(head) - ntok(tail_text))
    return clip_tokens(
        head + clip_tokens(md.get("question") or "", room, ntok) + tail_text, cfg.max_tokens, ntok
    )


def chunk_record(rec: dict[str, Any], cfg: ChunkingConfig, ntok: TokenCounter) -> list[Chunk]:
    if rec["source_type"] in cfg.max_tokens_by_source:
        cfg = cfg.model_copy(update={"max_tokens": cfg.max_tokens_by_source[rec["source_type"]]})
    base = _base(rec)
    items: list[tuple[str, str, str]] = []
    if rec["source_type"] in ("issue", "discussion"):
        items.append(("qa", rec["title"], qa_card(rec, cfg, ntok)))
        budget = cfg.max_tokens - ntok(rec["title"])
        thread = pack(split_blocks(rec["body"]), budget, ntok)[: cfg.max_chunks_per_record]
        items += [("thread", rec["title"], f"{rec['title']}\n\n{p}") for p in thread]
    else:
        items = list(chunk_sectioned(rec, cfg, ntok))
    return [
        Chunk(
            chunk_id=f"{rec['id']}#{i:03d}",
            kind=kind,
            heading=heading,
            text=text,
            n_tokens=ntok(text),
            **base,
        )
        for i, (kind, heading, text) in enumerate(items)
    ]
