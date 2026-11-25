"""LLM interface and response cache.

Every call goes through `CachedLLM`, keyed by sha256 of (backend, model, revision, generation
params, system prompt, user prompt). A rerun of an answer eval is then free and byte-identical,
and `offline=True` turns a cache miss into an error instead of a model call, so a reviewer
can re-score cached answers without the model or an API key.
"""

from __future__ import annotations

import gzip
import hashlib
import inspect
import json
import logging
import os
import time
from collections.abc import Callable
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


# Streaming callback: receives each text delta as it is generated, or None when a dropped call
# restarts and what was streamed so far must be discarded. The final LLMResponse is authoritative
# (e.g. a refusal returns empty text even if some text was streamed).
OnText = Callable[[str | None], None]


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

    def complete(self, req: LLMRequest) -> LLMResponse:
        """Backends may also accept `on_text: OnText | None = None` to stream text deltas."""
        ...


class CacheMiss(RuntimeError):
    pass


# Claude list prices, USD per million tokens (input, output). Output includes thinking.
PRICES = {"opus-5-5": (4.0, 20.0), "sonnet-5-5": (2.0, 10.0), "haiku-5-5": (0.10, 0.50)}
BUDGET_USD = float(os.environ.get("VLLM_RAG_BUDGET_USD", "50"))


class BudgetExceeded(RuntimeError):
    pass


# Spend so far per cache dir, shared by every CachedLLM in this process: a run can use several
# Claude models at once (answerer, selector, rewriter), and each must see the others' calls.
# Read from disk once per dir, then incremented. Not shared across concurrent processes, and a
# retried call's abandoned attempt (a dropped stream) isn't counted, since its usage is unknown.
_SPENT: dict[Path, float] = {}


def response_cost(resp: dict[str, Any]) -> float:
    """Estimated USD for one cached Claude response (0 for local models and unknown ones)."""
    price = next((p for k, p in PRICES.items() if k in (resp.get("model") or "")), None)
    u = resp.get("usage") or {}
    return (
        (u.get("input_tokens", 0) * price[0] + u.get("output_tokens", 0) * price[1]) / 1e6 if price else 0.0
    )


def spend_by_model(cache_dir: Path) -> dict[str, dict[str, float]]:
    """Calls, tokens and estimated USD per model, from every response in the cache."""
    out: dict[str, dict[str, float]] = {}
    for path in cache_dir.glob("*/*.json"):
        resp = json.loads(path.read_text())["response"]
        row = out.setdefault(
            resp.get("model") or "?", {"calls": 0, "input_tokens": 0, "output_tokens": 0, "usd": 0.0}
        )
        u = resp.get("usage") or {}
        row["calls"] += 1
        row["input_tokens"] += u.get("input_tokens", 0)
        row["output_tokens"] += u.get("output_tokens", 0)
        row["usd"] += response_cost(resp)
    return out


class CachedLLM:
    def __init__(self, inner: LLM, cache_dir: Path, offline: bool = False) -> None:
        self.inner = inner
        self.cache_dir = cache_dir
        self.offline = offline
        self.stats = {"hits": 0, "misses": 0}

    def _check_budget(self) -> None:
        """Refuse a paid call once the cache's recorded spend reaches BUDGET_USD."""
        if self.inner.identity().get("backend") != "claude":
            return
        key = self.cache_dir.resolve()
        if key not in _SPENT:
            _SPENT[key] = sum(r["usd"] for r in spend_by_model(self.cache_dir).values())
        if _SPENT[key] >= BUDGET_USD:
            raise BudgetExceeded(
                f"estimated API spend ${_SPENT[key]:.2f} has reached the ${BUDGET_USD:.0f} budget "
                "(VLLM_RAG_BUDGET_USD); cached responses still replay"
            )

    def identity(self) -> dict[str, Any]:
        return self.inner.identity()

    def key(self, req: LLMRequest) -> str:
        payload = {"llm": self.inner.identity(), "request": asdict(req)}
        return hashlib.sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest()

    def complete(self, req: LLMRequest, on_text: OnText | None = None) -> LLMResponse:
        """A cache hit returns at once without calling `on_text`; a miss streams through it when
        the backend supports streaming."""
        key = self.key(req)
        path = self.cache_dir / key[:2] / f"{key}.json"
        if path.exists():
            self.stats["hits"] += 1
            resp = LLMResponse(**json.loads(path.read_text())["response"])
            resp.cached = True
            return resp
        if self.offline:
            raise CacheMiss(f"no cached response for {key} and offline mode is on")
        self._check_budget()
        self.stats["misses"] += 1
        if on_text is not None and "on_text" in inspect.signature(self.inner.complete).parameters:
            resp = self.inner.complete(req, on_text=on_text)
        else:  # no streaming support: the whole answer arrives at the end
            resp = self.inner.complete(req)
        key = self.cache_dir.resolve()
        if key in _SPENT:
            _SPENT[key] += response_cost(asdict(resp))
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

    def complete(self, req: LLMRequest, on_text: OnText | None = None) -> LLMResponse:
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
            if on_text is not None and last.text:
                on_text(last.text)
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

    def complete(self, req: LLMRequest, on_text: OnText | None = None) -> LLMResponse:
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
            if attempt and on_text is not None:
                on_text(None)  # the retried call streams from the start again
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
                    for event in stream:
                        if time.perf_counter() - attempt_start > CALL_DEADLINE_S:
                            raise TimeoutError(f"no complete response in {CALL_DEADLINE_S}s")
                        if on_text is not None and getattr(event, "type", None) == "content_block_delta":
                            delta = event.delta
                            if getattr(delta, "type", None) == "text_delta":
                                on_text(delta.text)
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
