"""LLM cache and the Claude backend's request shape (no network, no model)."""

import sys
import types

import pytest

from vllm_rag.llm import CachedLLM, CacheMiss, LLMRequest, LLMResponse
from vllm_rag.llm.base import ClaudeLLM, make_llm
from vllm_rag.rag.config import LLMConfig


class FakeLLM:
    def __init__(self, model="fake-1"):
        self.model = model
        self.calls = 0

    def identity(self):
        return {"backend": "fake", "model": self.model}

    def complete(self, req):
        self.calls += 1
        return LLMResponse(text=f"answer to {req.user}", model=self.model, stop_reason="end_turn")


REQ = LLMRequest(system="s", user="q1", max_tokens=100)


def test_cache_serves_repeat_calls_without_the_model(tmp_path):
    inner = FakeLLM()
    llm = CachedLLM(inner, tmp_path)
    first = llm.complete(REQ)
    second = llm.complete(REQ)
    assert inner.calls == 1 and not first.cached and second.cached
    assert second.text == first.text == "answer to q1"
    assert llm.stats == {"hits": 1, "misses": 1}


def test_cache_key_covers_model_and_prompt(tmp_path):
    a, b = CachedLLM(FakeLLM("m1"), tmp_path), CachedLLM(FakeLLM("m2"), tmp_path)
    assert a.key(REQ) != b.key(REQ)
    assert a.key(REQ) != a.key(LLMRequest(system="s", user="q2", max_tokens=100))
    assert a.key(REQ) != a.key(LLMRequest(system="s", user="q1", max_tokens=200))


def test_offline_miss_is_an_error_not_a_model_call(tmp_path):
    inner = FakeLLM()
    with pytest.raises(CacheMiss):
        CachedLLM(inner, tmp_path, offline=True).complete(REQ)
    assert inner.calls == 0


def test_unknown_backend_is_rejected(tmp_path):
    with pytest.raises(ValueError, match="unknown LLM backend"):
        make_llm(LLMConfig(backend="nope"), tmp_path)


class _Block:
    def __init__(self, type_, text=""):
        self.type, self.text = type_, text


class _Stream:
    def __init__(self, msg):
        self.msg = msg

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False

    def __iter__(self):
        return iter(["event"])

    def get_final_message(self):
        return self.msg


class _APIError(Exception):
    pass


def _fake_anthropic(monkeypatch, stop_reason, content, failures=()):
    """`failures`: exceptions the first calls raise, in order, before the stream succeeds."""
    sent = {}
    usage = types.SimpleNamespace(input_tokens=10, output_tokens=5)
    msg = types.SimpleNamespace(
        stop_reason=stop_reason, content=content, model="claude-opus-5-5", usage=usage
    )
    pending = list(failures)

    class Messages:
        def stream(self, **kwargs):
            sent.update(kwargs)
            sent["calls"] = sent.get("calls", 0) + 1
            if pending:
                raise pending.pop(0)
            return _Stream(msg)

    class Client:
        beta = types.SimpleNamespace(messages=Messages())

    fake = types.SimpleNamespace(
        Anthropic=Client,
        APIConnectionError=_APIError,
        InternalServerError=_APIError,
        RateLimitError=_APIError,
    )
    monkeypatch.setitem(sys.modules, "anthropic", fake)
    return sent


def test_claude_request_uses_effort_and_server_side_fallbacks(monkeypatch):
    sent = _fake_anthropic(monkeypatch, "end_turn", [_Block("thinking"), _Block("text", "Use --x [1].")])
    cfg = LLMConfig(backend="claude", model="claude-opus-5-5", revision=None, effort="medium")
    resp = ClaudeLLM(cfg).complete(REQ)
    assert resp.text == "Use --x [1]." and resp.stop_reason == "end_turn"
    assert sent["model"] == "claude-opus-5-5" and sent["system"] == "s"
    assert sent["output_config"] == {"effort": "medium"}
    assert sent["fallbacks"] == "default" and sent["betas"] == ["server-side-fallback-2026-07-01"]
    assert "temperature" not in sent  # rejected by current models


def test_claude_refusal_returns_no_text(monkeypatch):
    _fake_anthropic(monkeypatch, "refusal", [_Block("text", "partial")])
    resp = ClaudeLLM(LLMConfig(backend="claude", model="claude-opus-5-5")).complete(REQ)
    assert resp.text == "" and resp.stop_reason == "refusal"


def test_claude_retries_a_dropped_stream(monkeypatch):
    import httpx2

    monkeypatch.setattr("vllm_rag.llm.base.time.sleep", lambda s: None)
    sent = _fake_anthropic(
        monkeypatch, "end_turn", [_Block("text", "ok")], failures=[httpx2.ReadTimeout("timed out")]
    )
    resp = ClaudeLLM(LLMConfig(backend="claude", model="claude-opus-5-5")).complete(REQ)
    assert resp.text == "ok" and sent["calls"] == 2


def test_claude_gives_up_after_the_retries(monkeypatch):
    from vllm_rag.llm.base import RETRIES

    monkeypatch.setattr("vllm_rag.llm.base.time.sleep", lambda s: None)
    _fake_anthropic(monkeypatch, "end_turn", [], failures=[_APIError("down")] * (RETRIES + 1))
    with pytest.raises(_APIError):
        ClaudeLLM(LLMConfig(backend="claude", model="claude-opus-5-5")).complete(REQ)


def test_claude_abandons_a_stalled_stream(monkeypatch):
    from vllm_rag.llm.base import RETRIES

    monkeypatch.setattr("vllm_rag.llm.base.time.sleep", lambda s: None)
    monkeypatch.setattr("vllm_rag.llm.base.CALL_DEADLINE_S", -1)  # every stream is "too slow"
    sent = _fake_anthropic(monkeypatch, "end_turn", [_Block("text", "ok")])
    with pytest.raises(TimeoutError):
        ClaudeLLM(LLMConfig(backend="claude", model="claude-opus-5-5")).complete(REQ)
    assert sent["calls"] == RETRIES + 1


def test_exported_responses_replay_offline(tmp_path):
    from vllm_rag.llm.base import export_responses, import_responses

    live = CachedLLM(FakeLLM(), tmp_path / "a")
    live.complete(REQ)
    n = export_responses(tmp_path / "a", tmp_path / "r.jsonl.gz")
    assert n == 1
    assert import_responses(tmp_path / "r.jsonl.gz", tmp_path / "b") == {"imported": 1, "present": 0}
    replay = CachedLLM(FakeLLM(), tmp_path / "b", offline=True)  # same identity, empty model
    assert replay.complete(REQ).text == "answer to q1"
    exported = (tmp_path / "r.jsonl.gz").read_bytes()
    import gzip

    assert b"q1" not in gzip.decompress(exported).replace(b"answer to q1", b"")  # no prompts


class FakePaid(FakeLLM):
    def identity(self):
        return {"backend": "claude", "model": "claude-opus-5-5"}

    def complete(self, req):
        self.calls += 1
        return LLMResponse(
            text="x",
            model="claude-opus-5-5",
            stop_reason="end_turn",
            usage={"input_tokens": 1_000_000, "output_tokens": 0},
        )


def test_budget_stops_paid_calls_but_not_replays(tmp_path, monkeypatch):
    from vllm_rag.llm import BudgetExceeded

    monkeypatch.setattr("vllm_rag.llm.base.BUDGET_USD", 5.0)
    monkeypatch.setattr("vllm_rag.llm.base._SPENT", {})
    inner = FakePaid()
    llm = CachedLLM(inner, tmp_path)
    llm.complete(REQ)  # $4 recorded
    llm.complete(LLMRequest(system="s", user="q2", max_tokens=100))  # $8: over after this
    with pytest.raises(BudgetExceeded):
        llm.complete(LLMRequest(system="s", user="q3", max_tokens=100))
    assert llm.complete(REQ).cached and inner.calls == 2  # replays still work
    with pytest.raises(BudgetExceeded):  # a new instance sees the same spend
        CachedLLM(FakePaid(), tmp_path).complete(LLMRequest(system="s", user="q4", max_tokens=100))
    monkeypatch.setattr("vllm_rag.llm.base._SPENT", {})
    with pytest.raises(BudgetExceeded):  # and so does a fresh process, from the cache on disk
        CachedLLM(FakePaid(), tmp_path).complete(LLMRequest(system="s", user="q5", max_tokens=100))


def test_budget_is_shared_by_several_models_in_one_run(tmp_path, monkeypatch):
    from vllm_rag.llm import BudgetExceeded

    monkeypatch.setattr("vllm_rag.llm.base.BUDGET_USD", 5.0)
    monkeypatch.setattr("vllm_rag.llm.base._SPENT", {})
    a, b, c = (CachedLLM(FakePaid(), tmp_path) for _ in range(3))
    for llm in (a, b, c):  # each primes its view before anyone spends
        llm._check_budget()
    a.complete(LLMRequest(system="s", user="1", max_tokens=1))  # $4
    b.complete(LLMRequest(system="s", user="2", max_tokens=1))  # $8: now over
    with pytest.raises(BudgetExceeded):
        c.complete(LLMRequest(system="s", user="3", max_tokens=1))


# -- streaming (web UI) ----------------------------------------------------------------------


def _delta(text):
    return types.SimpleNamespace(
        type="content_block_delta", delta=types.SimpleNamespace(type="text_delta", text=text)
    )


def test_claude_streams_text_deltas(monkeypatch):
    _fake_anthropic(monkeypatch, "end_turn", [_Block("thinking"), _Block("text", "Use --x [1].")])
    thinking = types.SimpleNamespace(
        type="content_block_delta", delta=types.SimpleNamespace(type="thinking_delta", thinking="hmm")
    )
    monkeypatch.setattr(
        _Stream, "__iter__", lambda self: iter([thinking, _delta("Use --x"), _delta(" [1].")])
    )
    got = []
    resp = ClaudeLLM(LLMConfig(backend="claude", model="claude-opus-5-5")).complete(REQ, on_text=got.append)
    assert got == ["Use --x", " [1]."]  # text only, never thinking
    assert resp.text == "Use --x [1]."


def test_claude_stream_reset_on_retry(monkeypatch):
    import httpx2

    monkeypatch.setattr("vllm_rag.llm.base.time.sleep", lambda s: None)
    _fake_anthropic(monkeypatch, "end_turn", [_Block("text", "ok")], failures=[httpx2.ReadTimeout("t")])
    monkeypatch.setattr(_Stream, "__iter__", lambda self: iter([_delta("ok")]))
    got = []
    ClaudeLLM(LLMConfig(backend="claude", model="claude-opus-5-5")).complete(REQ, on_text=got.append)
    assert got == [None, "ok"]  # None: discard what the dropped attempt streamed


def test_cached_llm_streams_only_on_a_miss(tmp_path):
    class Streaming(FakeLLM):
        def complete(self, req, on_text=None):
            if on_text:
                on_text("answer ")
                on_text("to q1")
            return super().complete(req)

    got = []
    llm = CachedLLM(Streaming(), tmp_path)
    assert llm.complete(REQ, on_text=got.append).text == "answer to q1"
    assert got == ["answer ", "to q1"]
    got.clear()
    hit = llm.complete(REQ, on_text=got.append)
    assert hit.cached and got == []  # a cache hit returns the whole answer at once
    assert CachedLLM(FakeLLM(), tmp_path / "x").complete(REQ, on_text=got.append).text == "answer to q1"
