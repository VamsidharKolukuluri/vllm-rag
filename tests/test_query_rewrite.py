"""Query rewrite (ANS-9): the call, and that retrieval appends the rewrite after cleaning."""

from vllm_rag.llm import CachedLLM, LLMResponse
from vllm_rag.rag.query_rewrite import rewrite_query


class FakeRewriter:
    def identity(self):
        return {"backend": "fake", "model": "rw-1"}

    def complete(self, req):
        return LLMResponse(
            text="  [Bugfix] GGUF: fix PosixPath startswith  \n", model="rw-1", stop_reason="end_turn"
        )


def test_rewrite_returns_stripped_text_and_cache_key(tmp_path):
    text, meta = rewrite_query("Crash loading GGUF", CachedLLM(FakeRewriter(), tmp_path), 100)
    assert text == "[Bugfix] GGUF: fix PosixPath startswith"
    assert meta["text"] == text and meta["cache_key"]
