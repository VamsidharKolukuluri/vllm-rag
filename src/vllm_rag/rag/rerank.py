"""Cross-encoder reranking of first-stage candidates.

A cross-encoder reads (query, chunk) together, so it can match a long noisy question to the
right passage where independent embeddings can't. It's too slow to score the whole index, so
it re-orders the top `top_n` hybrid candidates; the rest keep their first-stage order.
"""

from __future__ import annotations

from .config import RerankConfig
from .indexes import ChunkStore, Hit, resolve_device


class Reranker:
    def __init__(self, cfg: RerankConfig, device: str = "auto") -> None:
        from sentence_transformers import CrossEncoder

        self.cfg = cfg
        self.model = CrossEncoder(
            cfg.model, revision=cfg.revision, device=resolve_device(device), max_length=cfg.max_length
        )

    def rerank(self, query: str, hits: list[Hit], store: ChunkStore) -> list[Hit]:
        head, tail = hits[: self.cfg.top_n], hits[self.cfg.top_n :]
        if not head:
            return hits
        scores = self.model.predict(
            [(query, store.chunks[i]["text"]) for i, _ in head],
            batch_size=self.cfg.batch_size,
            show_progress_bar=False,
        )
        # sort by cross-encoder score; ties keep first-stage order (stable, deterministic)
        order = sorted(range(len(head)), key=lambda j: (-float(scores[j]), j))
        return [(head[j][0], float(scores[j])) for j in order] + tail
