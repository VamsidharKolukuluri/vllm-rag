"""Retrieval indexes over chunks: BM25 (lexical), dense (bge, exact numpy search), hybrid (RRF).

All retrievers share one interface, `search(query, k, exclude, depth, mask) -> [(chunk_idx, score)]`.
- `exclude`: record ids to drop. The eval uses it to keep a question's own issue out of its
  results, otherwise the "retrieval" would just find the question itself.
- `mask`: boolean array over chunks (see `ChunkStore.mask`), applied *before* ranking so a
  restricted search (one source, one version) is as deep as an unrestricted one.
"""

from __future__ import annotations

import hashlib
import json
import logging
from collections.abc import Sequence
from pathlib import Path

import numpy as np

from .config import EmbeddingConfig

log = logging.getLogger(__name__)

Hit = tuple[int, float]


class ChunkStore:
    """Chunk metadata, aligned by position with every index built from it."""

    def __init__(self, chunks: list[dict]) -> None:
        self.chunks = chunks
        self.record_of = [c["record_id"] for c in chunks]
        self.source = np.array([c["source_type"] for c in chunks])
        self._masks: dict[tuple, np.ndarray] = {}

    def mask(
        self, sources: frozenset[str] | None = None, version: str | None = None, version_sources=("docs",)
    ) -> np.ndarray | None:
        """Chunks allowed for a query: from `sources` (None = all), and for `version_sources`
        only chunks whose `versions` include `version` (None = any)."""
        if sources is None and version is None:
            return None
        key = (sources, version, tuple(version_sources))
        if key not in self._masks:
            m = np.ones(len(self.chunks), dtype=bool)
            if sources is not None:
                m &= np.isin(self.source, list(sources))
            if version is not None:
                versioned = np.isin(self.source, list(version_sources))
                has_v = np.array([version in c["versions"] for c in self.chunks])
                m &= ~versioned | has_v
            self._masks[key] = m
        return self._masks[key]

    @classmethod
    def load(cls, path: Path) -> ChunkStore:
        with path.open() as f:
            return cls([json.loads(line) for line in f])

    def __len__(self) -> int:
        return len(self.chunks)


def _filter(hits: list[Hit], store: ChunkStore, exclude: set[str], k: int) -> list[Hit]:
    out = [h for h in hits if store.record_of[h[0]] not in exclude]
    return out[:k]


# --------------------------------------------------------------------------- BM25


class BM25Index:
    name = "bm25"

    def __init__(self, store: ChunkStore, retriever=None) -> None:
        import bm25s
        import Stemmer

        self.store = store
        self.stemmer = Stemmer.Stemmer("english")
        self._bm25s = bm25s
        self.retriever = retriever

    def _tokenize(self, texts: Sequence[str]):
        return self._bm25s.tokenize(list(texts), stopwords="en", stemmer=self.stemmer, show_progress=False)

    def build(self) -> BM25Index:
        self.retriever = self._bm25s.BM25()
        self.retriever.index(self._tokenize([c["text"] for c in self.store.chunks]), show_progress=False)
        return self

    def save(self, path: Path) -> None:
        self.retriever.save(str(path))

    @classmethod
    def load(cls, path: Path, store: ChunkStore) -> BM25Index:
        import bm25s

        return cls(store, bm25s.BM25.load(str(path)))

    def search(
        self,
        query: str,
        k: int,
        exclude: set[str] | None = None,
        depth: int = 100,
        mask: np.ndarray | None = None,
    ) -> list[Hit]:
        tokens = self._tokenize([query])
        if not tokens.ids or not tokens.ids[0]:
            return []
        depth = min(depth + 50, len(self.store))
        weight = None if mask is None else mask.astype(np.float32)
        docs, scores = self.retriever.retrieve(tokens, k=depth, show_progress=False, weight_mask=weight)
        hits = [(int(d), float(s)) for d, s in zip(docs[0], scores[0], strict=True) if s > 0]
        return _filter(hits, self.store, exclude or set(), k)


# -------------------------------------------------------------------------- dense


def resolve_device(device: str) -> str:
    if device != "auto":
        return device
    import torch

    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


class DenseIndex:
    name = "dense"

    def __init__(self, store: ChunkStore, cfg: EmbeddingConfig, embeddings: np.ndarray | None = None) -> None:
        self.store = store
        self.cfg = cfg
        self.embeddings = embeddings
        self._model = None

    @property
    def model(self):
        if self._model is None:
            from sentence_transformers import SentenceTransformer

            self._model = SentenceTransformer(
                self.cfg.model, revision=self.cfg.revision, device=resolve_device(self.cfg.device)
            )
        return self._model

    def _encode(self, texts: list[str], progress: bool = False) -> np.ndarray:
        emb = self.model.encode(
            texts,
            batch_size=self.cfg.batch_size,
            normalize_embeddings=True,
            convert_to_numpy=True,
            show_progress_bar=progress,
        )
        return np.asarray(emb, dtype=np.float32)

    def build(self, cache: EmbeddingCache | None = None) -> DenseIndex:
        texts = [c["text"] for c in self.store.chunks]
        keys = [hashlib.sha256(t.encode()).hexdigest() for t in texts]
        known = cache.get_many(keys) if cache else {}
        todo = sorted(
            {k: i for i, k in enumerate(keys) if k not in known}.values(), key=lambda i: -len(texts[i])
        )
        log.info(
            "embedding %d unique texts (%d chunks; %d texts already cached)",
            len(todo),
            len(keys),
            len(known),
        )
        if todo:
            # longest-first in a fixed order: fewer padding tokens per batch
            fresh = self._encode([texts[i] for i in todo], progress=True)
            new = {keys[i]: fresh[j] for j, i in enumerate(todo)}
            known.update(new)
            if cache:
                cache.put_many(new)
        self.embeddings = np.stack([known[k] for k in keys]).astype(np.float32)
        return self

    def save(self, path: Path) -> str:
        path.mkdir(parents=True, exist_ok=True)
        np.save(path / "embeddings.npy", self.embeddings)
        return hashlib.sha256(self.embeddings.tobytes()).hexdigest()

    @classmethod
    def load(cls, path: Path, store: ChunkStore, cfg: EmbeddingConfig) -> DenseIndex:
        emb = np.load(path / "embeddings.npy")
        if emb.shape[0] != len(store):
            raise ValueError(f"embeddings ({emb.shape[0]}) and chunks ({len(store)}) are out of sync")
        return cls(store, cfg, emb)

    def encode_queries(self, queries: list[str]) -> np.ndarray:
        return self._encode([self.cfg.query_instruction + q for q in queries])

    def search_vector(
        self,
        qvec: np.ndarray,
        k: int,
        exclude: set[str] | None = None,
        depth: int = 100,
        mask: np.ndarray | None = None,
    ) -> list[Hit]:
        # Exact inner-product search in numpy. (faiss IndexFlatIP did the same, but its OpenMP
        # runtime segfaulted next to torch's own libomp on macOS. At 78k x 384 one matvec is ms.)
        scores = self.embeddings @ qvec.astype(np.float32)
        if mask is not None:
            scores = np.where(mask, scores, -np.inf)
        n = min(depth + 50, int(np.isfinite(scores).sum()))
        if n == 0:
            return []
        top = np.argpartition(-scores, n - 1)[:n]
        top = top[np.lexsort((top, -scores[top]))]  # by score desc, ties by index: deterministic
        hits = [(int(i), float(scores[i])) for i in top]
        return _filter(hits, self.store, exclude or set(), k)

    def search(
        self,
        query: str,
        k: int,
        exclude: set[str] | None = None,
        depth: int = 100,
        mask: np.ndarray | None = None,
    ) -> list[Hit]:
        return self.search_vector(self.encode_queries([query])[0], k, exclude, depth, mask)


class EmbeddingCache:
    """sha256(chunk text) -> embedding, per model revision, so chunking experiments only
    re-embed the chunks they changed. Stored as keys.txt + vectors.npy (append-only)."""

    def __init__(self, path: Path) -> None:
        self.path = path
        self._index: dict[str, int] | None = None
        self._vectors: np.ndarray | None = None

    def _load(self) -> None:
        if self._index is not None:
            return
        keys_file, vec_file = self.path / "keys.txt", self.path / "vectors.npy"
        if keys_file.exists() and vec_file.exists():
            keys = keys_file.read_text().split()
            self._vectors = np.load(vec_file)
            self._index = {k: i for i, k in enumerate(keys)}
        else:
            self._index, self._vectors = {}, None

    def get_many(self, keys: list[str]) -> dict[str, np.ndarray]:
        self._load()
        return {k: self._vectors[self._index[k]] for k in set(keys) if k in self._index}

    def put_many(self, items: dict[str, np.ndarray]) -> None:
        self._load()
        new = sorted(k for k in items if k not in self._index)
        if not new:
            return
        block = np.stack([items[k] for k in new]).astype(np.float32)
        self._vectors = block if self._vectors is None else np.concatenate([self._vectors, block])
        for k in new:
            self._index[k] = len(self._index)
        self.path.mkdir(parents=True, exist_ok=True)
        np.save(self.path / "vectors.npy", self._vectors)
        (self.path / "keys.txt").write_text("\n".join(sorted(self._index, key=self._index.get)) + "\n")


# ------------------------------------------------------------------------- hybrid


def rrf(rankings: list[list[Hit]], k: int, rrf_k: int = 60, weights: list[float] | None = None) -> list[Hit]:
    """(Weighted) reciprocal rank fusion: score = sum w_i / (rrf_k + rank_i). Ties break by chunk index."""
    weights = weights or [1.0] * len(rankings)
    scores: dict[int, float] = {}
    for ranking, w in zip(rankings, weights, strict=True):
        for rank, (idx, _) in enumerate(ranking, start=1):
            scores[idx] = scores.get(idx, 0.0) + w / (rrf_k + rank)
    return sorted(scores.items(), key=lambda kv: (-kv[1], kv[0]))[:k]
