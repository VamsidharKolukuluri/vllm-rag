"""The retrieval pipeline rebuilt from LangChain components.

Same chunks, same embedding model and the same document vectors as `rag/indexes.py`; what
changes is the retrieval stack:

| step            | hand-built (`rag/`)                 | LangChain (`lc/`)                              |
|-----------------|-------------------------------------|------------------------------------------------|
| lexical         | bm25s, stopwords + Snowball         | `BM25Retriever` (rank_bm25 Okapi)              |
| dense           | exact numpy inner product           | `Chroma` (HNSW, cosine) + `HuggingFaceEmbeddings` |
| hybrid          | reciprocal rank fusion              | `EnsembleRetriever` (weighted RRF)             |
| source filter   | boolean mask applied before ranking | one BM25 index per source group; Chroma `where` |
| leakage guard   | `exclude` record ids                | a small `BaseRetriever` wrapper; Chroma `$nin` |

Everything here needs `uv sync --extra langchain`.
"""

from __future__ import annotations

import hashlib
import json
import logging
import time
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

import numpy as np
from langchain_core.callbacks import CallbackManagerForRetrieverRun
from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings
from langchain_core.retrievers import BaseRetriever

from ..rag.config import EmbeddingConfig

log = logging.getLogger(__name__)

GROUP_OF = {"docs": "docs", "issue": "threads", "discussion": "threads", "release_notes": "release_notes"}
GROUPS = ("docs", "threads", "release_notes")
COLLECTION = "vllm_chunks"
BUILD_STATS = "build_stats.json"
ADD_BATCH = 4000  # Chroma caps one upsert at a few thousand rows


# ---------------------------------------------------------------------- documents


def to_documents(chunks: Sequence[dict]) -> list[Document]:
    """One LangChain `Document` per chunk. `chunk_idx` is the row in chunks.jsonl, so results
    can be scored by the same code as the hand-built pipeline."""
    docs = []
    for i, c in enumerate(chunks):
        meta = {
            "chunk_idx": i,
            "chunk_id": c["chunk_id"],
            "record_id": c["record_id"],
            "source_type": c.get("source_type") or "docs",
            "group": GROUP_OF.get(c.get("source_type") or "docs", "docs"),
            "title": c.get("title") or "",
            "url": c.get("url") or "",
            "path": c.get("path") or "",  # Chroma metadata cannot hold None
            "versions": ",".join(c.get("versions") or []),
        }
        docs.append(Document(page_content=c["text"], metadata=meta, id=c["chunk_id"]))
    return docs


# --------------------------------------------------------------------- embeddings


def hf_embeddings(cfg: EmbeddingConfig, device: str = "cpu") -> Embeddings:
    """bge through LangChain, configured like `DenseIndex`: pinned revision, normalised
    vectors, and the query instruction prepended to queries only."""
    from langchain_huggingface import HuggingFaceEmbeddings

    encode = {"normalize_embeddings": True, "batch_size": cfg.batch_size}
    return HuggingFaceEmbeddings(
        model_name=cfg.model,
        model_kwargs={"device": device, "revision": cfg.revision},
        encode_kwargs=encode,
        query_encode_kwargs={**encode, "prompt": cfg.query_instruction} if cfg.query_instruction else {},
    )


class ReusedEmbeddings(Embeddings):
    """Serves document vectors that are already computed and delegates the rest.

    The index stores one vector per chunk from the same model, so the Chroma store is filled
    with exactly the vectors the hand-built pipeline searches. `lc eval` checks that the
    delegate reproduces a sample of them. Query vectors are memoised: one question is searched
    in several source scopes.
    """

    def __init__(self, inner: Embeddings, texts: Sequence[str] = (), vectors: np.ndarray | None = None):
        self.inner = inner
        self.known = {self._key(t): i for i, t in enumerate(texts)}
        self.vectors = vectors
        self.queries: dict[str, list[float]] = {}
        self.reused = self.computed = 0

    @staticmethod
    def _key(text: str) -> str:
        return hashlib.sha256(text.encode()).hexdigest()

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        rows = [self.known.get(self._key(t)) for t in texts]
        missing = [t for t, r in zip(texts, rows, strict=True) if r is None]
        fresh = iter(self.inner.embed_documents(missing) if missing else [])
        self.reused += len(texts) - len(missing)
        self.computed += len(missing)
        return [next(fresh) if r is None else self.vectors[r].tolist() for r in rows]

    def embed_query(self, text: str) -> list[float]:
        if text not in self.queries:
            self.queries[text] = self.inner.embed_query(text)
        return self.queries[text]


# ------------------------------------------------------------------- vector store


def open_chroma(persist_dir: Path, embeddings: Embeddings):
    from langchain_chroma import Chroma

    # ef_search above the deepest k we ask for (150), so HNSW is not the thing cutting recall
    return Chroma(
        collection_name=COLLECTION,
        embedding_function=embeddings,
        persist_directory=str(persist_dir),
        collection_configuration={"hnsw": {"space": "cosine", "ef_search": 400, "ef_construction": 200}},
    )


def build_chroma(persist_dir: Path, docs: Sequence[Document], embeddings: Embeddings):
    """Fill the collection, skipping when it already holds every chunk."""
    store = open_chroma(persist_dir, embeddings)
    have = store._collection.count()
    if have == len(docs):
        return store
    if have:
        store.reset_collection()
    t = time.perf_counter()
    for start in range(0, len(docs), ADD_BATCH):
        store.add_documents(list(docs[start : start + ADD_BATCH]))
        log.info("chroma: %d / %d", min(start + ADD_BATCH, len(docs)), len(docs))
    stats = {
        "chunks": len(docs),
        "seconds": round(time.perf_counter() - t, 1),
        "reused": getattr(embeddings, "reused", 0),
        "computed": getattr(embeddings, "computed", len(docs)),
    }
    (persist_dir / BUILD_STATS).write_text(json.dumps(stats))
    return store


def build_stats(persist_dir: Path) -> dict[str, Any]:
    path = persist_dir / BUILD_STATS
    return json.loads(path.read_text()) if path.exists() else {}


def chroma_filter(group: str | None, exclude: Sequence[str] = ()) -> dict[str, Any] | None:
    """The `where` clause for one source group minus excluded records (None = no filter)."""
    parts: list[dict[str, Any]] = []
    if group:
        parts.append({"group": group})
    if exclude:
        parts.append({"record_id": {"$nin": sorted(exclude)}})
    if not parts:
        return None
    return parts[0] if len(parts) == 1 else {"$and": parts}


def dense_retriever(store, group: str | None, exclude: Sequence[str], k: int) -> BaseRetriever:
    kwargs: dict[str, Any] = {"k": k}
    where = chroma_filter(group, exclude)
    if where:
        kwargs["filter"] = where
    return store.as_retriever(search_kwargs=kwargs)


# --------------------------------------------------------------------------- BM25


def stemmed_tokenizer() -> Callable[[str], list[str]]:
    """The hand-built pipeline's tokenisation (English stopwords + Snowball), for BM25Retriever."""
    import bm25s
    import Stemmer

    stemmer = Stemmer.Stemmer("english")

    def tokenize(text: str) -> list[str]:
        return bm25s.tokenize([text], stopwords="en", stemmer=stemmer, return_ids=False, show_progress=False)[
            0
        ]

    return tokenize


def bm25_retriever(docs: Sequence[Document], k: int, tokenizer: Callable[[str], list[str]] | None = None):
    """`BM25Retriever` over `docs`. Without a tokenizer it uses LangChain's default, `str.split`."""
    from langchain_community.retrievers import BM25Retriever

    kwargs = {"preprocess_func": tokenizer} if tokenizer else {}
    retriever = BM25Retriever.from_documents(list(docs), **kwargs)
    retriever.k = k
    return retriever


class WithoutRecords(BaseRetriever):
    """Drops results from excluded records and cuts to `depth`.

    The eval keeps a question's own issue out of its results. `BM25Retriever` has no filter
    argument, so the guard is a retriever around it.
    """

    inner: BaseRetriever
    exclude: frozenset[str] = frozenset()
    depth: int = 100

    def _get_relevant_documents(self, query: str, *, run_manager: CallbackManagerForRetrieverRun):
        docs = self.inner.invoke(query, config={"callbacks": run_manager.get_child()})
        return [d for d in docs if d.metadata["record_id"] not in self.exclude][: self.depth]


# ------------------------------------------------------------------------- hybrid


def ensemble(lexical: BaseRetriever, dense: BaseRetriever, rrf_k: int = 60, weights=(1.0, 1.0)):
    """Weighted reciprocal rank fusion of the two retrievers, keyed by chunk id."""
    from langchain_classic.retrievers import EnsembleRetriever

    return EnsembleRetriever(retrievers=[lexical, dense], weights=list(weights), c=rrf_k, id_key="chunk_id")


def chunk_ids(docs: Sequence[Document]) -> list[int]:
    return [int(d.metadata["chunk_idx"]) for d in docs]
