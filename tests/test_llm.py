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

    def get_final_message(self):
        return self.msg


def _fake_anthropic(monkeypatch, stop_reason, content):
    sent = {}
    usage = types.SimpleNamespace(input_tokens=10, output_tokens=5)
    msg = types.SimpleNamespace(
        stop_reason=stop_reason, content=content, model="claude-opus-5-5", usage=usage
    )

    class Messages:
        def stream(self, **kwargs):
            sent.update(kwargs)
            return _Stream(msg)

    class Client:
        beta = types.SimpleNamespace(messages=Messages())

    monkeypatch.setitem(sys.modules, "anthropic", types.SimpleNamespace(Anthropic=Client))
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
