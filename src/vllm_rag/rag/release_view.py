"""A release-notes source shown as its best-matching bullets (ANS-10).

Release notes are long bullet lists ("- [Bugfix] GGUF: fix AttributeError ... (#21579)"). The
128-token chunk retrieval picks for a release often holds other bullets than the fix, even
when the fix is in that release (docs/experiments.md, ANS-9/10). This view splits the whole
release into bullets, each prefixed by its section heading, and ranks them by BM25 against
the question within that release only.
"""

from __future__ import annotations

import re
from pathlib import Path

_BULLET = re.compile(r"^\s*[-*]\s+")


def split_bullets(body: str) -> list[str]:
    """Bullets of a release note, each as 'Section: text' (the nearest heading above it)."""
    out, section = [], ""
    for line in body.splitlines():
        if line.startswith("#"):
            section = line.lstrip("# ").strip()
        elif _BULLET.match(line) and len(line.strip()) > 3:
            text = _BULLET.sub("", line).strip()
            out.append(f"{section}: {text}" if section else text)
    return out


class ReleaseBullets:
    """Per-release BM25 over bullets, built lazily from data/corpus/release_notes.jsonl."""

    def __init__(self, corpus_dir: Path) -> None:
        import json

        import bm25s
        import Stemmer

        self._bm25s = bm25s
        self._stemmer = Stemmer.Stemmer("english")
        self._bodies: dict[str, str] = {}
        with (corpus_dir / "release_notes.jsonl").open() as f:
            for line in f:
                rec = json.loads(line)
                self._bodies[rec["id"]] = rec["body"]
        self._index: dict[str, tuple[list[str], object]] = {}

    def _tokenize(self, texts: list[str]):
        return self._bm25s.tokenize(texts, stopwords="en", stemmer=self._stemmer, show_progress=False)

    def top(self, record_id: str, query: str, n: int) -> list[str]:
        """The n bullets of `record_id` that best match `query`, best first ([] if unknown)."""
        if record_id not in self._bodies:
            return []
        if record_id not in self._index:
            bullets = split_bullets(self._bodies[record_id]) or [self._bodies[record_id]]
            retriever = self._bm25s.BM25()
            retriever.index(self._tokenize(bullets), show_progress=False)
            self._index[record_id] = (bullets, retriever)
        bullets, retriever = self._index[record_id]
        q = self._tokenize([query])
        if not q.ids or not q.ids[0]:
            return bullets[:n]
        docs, _ = retriever.retrieve(q, k=min(n, len(bullets)), show_progress=False)
        return [bullets[i] for i in docs[0]]

    def view(self, record_id: str, query: str, n: int) -> str | None:
        """The top-n bullets as a '- '-list, or None to fall back to the chunk."""
        top = self.top(record_id, query, n)
        return "\n".join(f"- {b}" for b in top) if top else None
