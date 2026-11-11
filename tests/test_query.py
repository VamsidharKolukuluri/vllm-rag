import pytest

from vllm_rag.rag.query import preprocess_query

Q = (
    "[Bug]: OOM with Qwen3 on 0.30.0\n\n### Your current environment\n\n"
    "_Environment (collect_env): vLLM 0.30.0 · PyTorch 2.9_\n\n### 🐛 Describe the bug\n\n"
    "Serving fails with OOM.\n\n```\nTraceback ...\nRuntimeError: CUDA out of memory\n```\n\nAny idea?"
)


def test_modes():
    assert preprocess_query(Q, "raw") == Q
    assert preprocess_query(Q, "title") == "[Bug]: OOM with Qwen3 on 0.30.0"
    clean = preprocess_query(Q, "clean")
    assert clean == "[Bug]: OOM with Qwen3 on 0.30.0\n\nServing fails with OOM.\n\nAny idea?"


def test_single_line_queries_unchanged_and_bad_mode():
    q = "What is the default value of `--max-model-len` in vLLM 0.29.0?"
    assert preprocess_query(q, "clean") == q == preprocess_query(q, "title")
    with pytest.raises(ValueError):
        preprocess_query(Q, "nope")
