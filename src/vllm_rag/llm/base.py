"""LLM interface and response cache.

Every call goes through `CachedLLM`, keyed by sha256 of (backend, model, revision, generation
params, system prompt, user prompt). A rerun of an answer eval is then free and byte-identical,
and `offline=True` turns a cache miss into an error instead of a model call, so a reviewer
can re-score cached answers without the model or an API key.
"""

from __future__ import annotations

import gzip
import hashlib
import json
import logging
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Protocol

from ..rag.config import LLMConfig

log = logging.getLogger(__name__)


@dataclass(frozen=True)
class LLMRequest:
    system: str
    user: str
    max_tokens: int


@dataclass
class LLMResponse:
    text: str
    model: str
    stop_reason: str  # end_turn | max_tokens | refusal | ...
    usage: dict[str, int] = field(default_factory=dict)
    seconds: float = 0.0
    cached: bool = False


class LLM(Protocol):
    def identity(self) -> dict[str, Any]:
        """Everything that changes the output besides the prompt (model, revision, params)."""
        ...

    def complete(self, req: LLMRequest) -> LLMResponse: ...


class CacheMiss(RuntimeError):
    pass


class CachedLLM:
    def __init__(self, inner: LLM, cache_dir: Path, offline: bool = False) -> None:
        self.inner = inner
        self.cache_dir = cache_dir
        self.offline = offline
        self.stats = {"hits": 0, "misses": 0}

    def identity(self) -> dict[str, Any]:
        return self.inner.identity()

    def key(self, req: LLMRequest) -> str:
        payload = {"llm": self.inner.identity(), "request": asdict(req)}
        return hashlib.sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest()

    def complete(self, req: LLMRequest) -> LLMResponse:
        key = self.key(req)
        path = self.cache_dir / key[:2] / f"{key}.json"
        if path.exists():
            self.stats["hits"] += 1
            resp = LLMResponse(**json.loads(path.read_text())["response"])
            resp.cached = True
            return resp
        if self.offline:
            raise CacheMiss(f"no cached response for {key} and offline mode is on")
        self.stats["misses"] += 1
        resp = self.inner.complete(req)
        path.parent.mkdir(parents=True, exist_ok=True)
        record = {"llm": self.inner.identity(), "request": asdict(req), "response": asdict(resp)}
        tmp = path.with_suffix(".tmp")
        tmp.write_text(json.dumps(record, indent=1, sort_keys=True))
        tmp.replace(path)
        return resp


def export_responses(cache_dir: Path, out: Path, keys: set[str] | None = None) -> int:
    """Write cached responses (key, model identity, response; no prompts) to a gzipped JSONL.

    Committed alongside the answer-eval summaries, it lets anyone re-score the answer evals
    with `--offline-llm` on any machine: prompts are rebuilt locally from the corpus and
    looked up by their key, so a corpus or prompt change shows up as a cache miss.
    """
    rows = []
    for path in sorted(cache_dir.glob("*/*.json")):
        if keys is None or path.stem in keys:
            rec = json.loads(path.read_text())
            rows.append({"key": path.stem, "llm": rec["llm"], "response": rec["response"]})
    out.parent.mkdir(parents=True, exist_ok=True)
    with gzip.open(out, "wt") as f:
        for row in rows:
            f.write(json.dumps(row, sort_keys=True) + "\n")
    return len(rows)


def import_responses(src: Path, cache_dir: Path) -> dict[str, int]:
    """Load exported responses into the cache. Existing entries are left alone."""
    stats = {"imported": 0, "present": 0}
    with gzip.open(src, "rt") as f:
        for line in f:
            row = json.loads(line)
            path = cache_dir / row["key"][:2] / f"{row['key']}.json"
            if path.exists():
                stats["present"] += 1
                continue
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(
                json.dumps({"llm": row["llm"], "response": row["response"]}, indent=1, sort_keys=True)
            )
            stats["imported"] += 1
    return stats


class MLXLLM:
    """Local model on Apple silicon via mlx-lm. Greedy decoding, so output is deterministic."""

    def __init__(self, cfg: LLMConfig) -> None:
        self.cfg = cfg
        self._loaded = None

    def identity(self) -> dict[str, Any]:
        return {"backend": "mlx", "model": self.cfg.model, "revision": self.cfg.revision, "temperature": 0}

    def _load(self):
        if self._loaded is None:
            from mlx_lm import load

            self._loaded = load(self.cfg.model, revision=self.cfg.revision)
        return self._loaded

    def complete(self, req: LLMRequest) -> LLMResponse:
        from mlx_lm import stream_generate
        from mlx_lm.sample_utils import make_sampler

        model, tokenizer = self._load()
        messages = [{"role": "system", "content": req.system}, {"role": "user", "content": req.user}]
        prompt = tokenizer.apply_chat_template(messages, add_generation_prompt=True, tokenize=False)
        start = time.perf_counter()
        text, last = "", None
        for last in stream_generate(
            model, tokenizer, prompt, max_tokens=req.max_tokens, sampler=make_sampler(temp=0.0)
        ):
            text += last.text
        stop = "max_tokens" if last is not None and last.finish_reason == "length" else "end_turn"
        usage = {"input_tokens": last.prompt_tokens, "output_tokens": last.generation_tokens} if last else {}
        return LLMResponse(
            text=text.strip(),
            model=self.cfg.model,
            stop_reason=stop,
            usage=usage,
            seconds=round(time.perf_counter() - start, 2),
        )


RETRIES = 4  # transient Claude API failures, with 2/4/8/16 s backoff
CALL_DEADLINE_S = 300


class ClaudeLLM:
    """Claude through the official Anthropic SDK.

    Credentials come from the environment (ANTHROPIC_API_KEY or an `ant auth login` profile).
    Thinking is adaptive on current models and depth is set with `effort`. Server-side
    fallbacks (`fallbacks="default"`) re-run a request a safety classifier declines on the
    model Anthropic recommends for that category; a refusal that remains is returned as an
    empty answer with stop_reason "refusal", never as the model's text.
    """

    def __init__(self, cfg: LLMConfig) -> None:
        self.cfg = cfg
        self._client = None

    def identity(self) -> dict[str, Any]:
        return {"backend": "claude", "model": self.cfg.model, "effort": self.cfg.effort}

    def complete(self, req: LLMRequest) -> LLMResponse:
        import anthropic
        import httpx2

        if self._client is None:
            self._client = anthropic.Anthropic()
        start = time.perf_counter()
        kwargs: dict[str, Any] = {}
        if self.cfg.effort:
            kwargs["output_config"] = {"effort": self.cfg.effort}
        # The SDK retries failed requests, but not a stream that drops mid-response
        # (httpx2.ReadTimeout escapes raw), so retry the whole call a few times.
        transient = (
            anthropic.APIConnectionError,
            anthropic.InternalServerError,
            anthropic.RateLimitError,
            httpx2.TransportError,
            TimeoutError,
        )
        for attempt in range(RETRIES + 1):
            attempt_start = time.perf_counter()
            try:
                with self._client.beta.messages.stream(
                    model=self.cfg.model,
                    max_tokens=req.max_tokens,
                    system=req.system,
                    messages=[{"role": "user", "content": req.user}],
                    betas=["server-side-fallback-2026-07-01"],
                    fallbacks="default",
                    **kwargs,
                ) as stream:
                    # a stream can stall with the connection open (server pings keep the read
                    # timeout from firing), so give each call a wall-clock deadline
                    for _ in stream:
                        if time.perf_counter() - attempt_start > CALL_DEADLINE_S:
                            raise TimeoutError(f"no complete response in {CALL_DEADLINE_S}s")
                    msg = stream.get_final_message()
                break
            except transient as e:
                if attempt == RETRIES:
                    raise
                wait = 2 ** (attempt + 1)
                log.warning(
                    "claude call failed (%s: %s); retry %d in %ds", type(e).__name__, e, attempt + 1, wait
                )
                time.sleep(wait)
        text = (
            "" if msg.stop_reason == "refusal" else "".join(b.text for b in msg.content if b.type == "text")
        )
        return LLMResponse(
            text=text.strip(),
            model=msg.model,
            stop_reason=msg.stop_reason or "",
            usage={"input_tokens": msg.usage.input_tokens, "output_tokens": msg.usage.output_tokens},
            seconds=round(time.perf_counter() - start, 2),
        )


BACKENDS = {"mlx": MLXLLM, "claude": ClaudeLLM}


def make_llm(cfg: LLMConfig, cache_dir: Path, offline: bool = False) -> CachedLLM:
    if cfg.backend not in BACKENDS:
        raise ValueError(f"unknown LLM backend {cfg.backend!r}; expected one of {sorted(BACKENDS)}")
    return CachedLLM(BACKENDS[cfg.backend](cfg), cache_dir, offline)
