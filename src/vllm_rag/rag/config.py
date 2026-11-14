"""Typed loader for config/rag.yaml."""

from __future__ import annotations

import hashlib
from pathlib import Path

import yaml
from pydantic import BaseModel


class ChunkingConfig(BaseModel):
    max_tokens: int = 480
    min_tokens: int = 60
    qa_answer_tokens: int = 160
    max_chunks_per_record: int = 40
    # per source_type override of max_tokens (e.g. finer chunks for list-like release notes)
    max_tokens_by_source: dict[str, int] = {}


class EmbeddingConfig(BaseModel):
    model: str
    revision: str
    query_instruction: str = ""
    batch_size: int = 64
    device: str = "auto"


class RerankConfig(BaseModel):
    model: str
    revision: str
    top_n: int = 30  # hybrid candidates re-scored by the cross-encoder
    batch_size: int = 32
    max_length: int = 512


class RetrievalConfig(BaseModel):
    k: int = 10
    candidates: int = 100
    rrf_k: int = 60
    # RRF weights for [bm25, dense]; equal by default
    fusion_weights: list[float] = [1.0, 1.0]
    # raw | title | clean (see rag/query.py). Applied to the query text before retrieval.
    query_mode: str = "raw"
    rerank: RerankConfig | None = None
    # retriever per source list (docs / threads / release_notes) for the "routed" retriever
    routing: dict[str, str] = {"docs": "dense", "threads": "hybrid", "release_notes": "bm25"}


class EvalSetConfig(BaseModel):
    max: int | None = None


class EvalsConfig(BaseModel):
    max_query_chars: int = 1500
    sets: dict[str, EvalSetConfig]
    label_sheet_size: int = 250


class LLMConfig(BaseModel):
    backend: str = "mlx"  # mlx (local, Apple silicon) | claude (Anthropic API)
    model: str = "mlx-community/Qwen3-4B-Instruct-2507-4bit"
    revision: str | None = "50d427756c6b1b2fe0c0a10f67fbda1fc8e82c1b"  # pinned HF commit (mlx)
    effort: str | None = None  # claude only: low | medium | high | xhigh | max
    max_tokens: int = 700


class LLMRerankConfig(BaseModel):
    """LLM source selection from a deeper pool (ANS-7; src/vllm_rag/rag/source_select.py)."""

    enabled: bool = False
    llm: LLMConfig = LLMConfig(
        backend="claude", model="claude-haiku-5-5", revision=None, effort=None, max_tokens=4000
    )
    pool: dict[str, int] = {"docs": 10, "threads": 10, "release_notes": 20}  # candidates per list
    snippet_chars: int = 600  # excerpt per candidate, lines nearest the question


class QueryRewriteConfig(BaseModel):
    """Release-note-style query rewrite for retrieval (ANS-9; src/vllm_rag/rag/query_rewrite.py)."""

    enabled: bool = False
    llm: LLMConfig = LLMConfig(
        backend="claude", model="claude-haiku-5-5", revision=None, effort=None, max_tokens=2000
    )


class AnswerConfig(BaseModel):
    llm: LLMConfig = LLMConfig()
    # versioned: states the user's version, gives each source its versions and fix release,
    # and tells the model to recommend an upgrade. naive: same sources and rules without them.
    # strict: versioned + a stricter bar for answering (ANS-5).
    prompt: str = "versioned"
    retriever: str = "bm25"  # bm25 | dense | hybrid; per-source lists + docs version filter
    # sources given to the model from each list (record-level, best chunk per record)
    sources_per_list: dict[str, int] = {"docs": 3, "threads": 3, "release_notes": 2}
    dedupe_docs_pages: bool = False  # one version per docs page among the sources
    llm_rerank: LLMRerankConfig = LLMRerankConfig()
    query_rewrite: QueryRewriteConfig = QueryRewriteConfig()
    release_bullets: int = 0  # ANS-10: show a release as its top-n bullets (0 = best chunk)
    # fill each list's slots from the same deeper lists source selection uses, so a baseline
    # always gets sum(sources_per_list) sources (the context-size-matched control for ANS-8)
    fill_from_pool_depth: bool = False
    cache_dir: Path = Path("data/llm_cache")


class JudgeConfig(BaseModel):
    # a different model from the Claude answer config (claude-opus-5-5), to limit self-preference
    llm: LLMConfig = LLMConfig(
        backend="claude", model="claude-sonnet-5-5", revision=None, effort="low", max_tokens=4000
    )
    # model audit of the labels (eval audit-llm); the labels came from Claude labelling agents
    audit_llm: LLMConfig = LLMConfig(
        backend="claude", model="claude-sonnet-5-5", revision=None, effort="medium", max_tokens=6000
    )
    # blind adjudication of the proposed label fixes (eval adjudicate-fixes)
    adjudicate_llm: LLMConfig = LLMConfig(
        backend="claude", model="claude-opus-5-5", revision=None, effort="high", max_tokens=8000
    )


class RagConfig(BaseModel):
    corpus_dir: Path
    index_dir: Path
    embedding_cache_dir: Path = Path("data/emb_cache")
    eval_dir: Path
    seed: int = 13
    chunking: ChunkingConfig
    embedding: EmbeddingConfig
    retrieval: RetrievalConfig
    evals: EvalsConfig
    answer: AnswerConfig = AnswerConfig()
    judge: JudgeConfig = JudgeConfig()
    config_sha256: str = ""


def _merge(base: dict, override: dict) -> dict:
    out = dict(base)
    for k, v in override.items():
        out[k] = _merge(out[k], v) if isinstance(v, dict) and isinstance(out.get(k), dict) else v
    return out


def _resolve(path: Path) -> tuple[dict, list[bytes]]:
    """Load a config; `base: <path>` (relative to this file) is loaded first and deep-merged."""
    raw = path.read_bytes()
    data = yaml.safe_load(raw) or {}
    base_ref = data.pop("base", None)
    if base_ref is None:
        return data, [raw]
    base, raws = _resolve((path.parent / base_ref).resolve())
    return _merge(base, data), [*raws, raw]


def load_rag_config(path: Path) -> RagConfig:
    data, raws = _resolve(path)
    cfg = RagConfig.model_validate(data)
    # hash of every file in the chain, so an experiment's results trace back to base + diff
    cfg.config_sha256 = hashlib.sha256(b"\0".join(raws)).hexdigest()
    return cfg
