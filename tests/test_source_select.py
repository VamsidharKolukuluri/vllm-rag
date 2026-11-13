"""LLM source selection (ANS-7): parsing the selection and building candidate excerpts."""

from vllm_rag.llm import CachedLLM, LLMResponse
from vllm_rag.rag.source_select import candidate_block, parse_selection, select_sources


class FakeSelector:
    def __init__(self, reply):
        self.reply = reply

    def identity(self):
        return {"backend": "fake", "model": "sel-1"}

    def complete(self, req):
        return LLMResponse(text=self.reply, model="sel-1", stop_reason="end_turn")


CHUNKS = [
    {
        "record_id": "docs:a",
        "source_type": "docs",
        "title": "LoRA",
        "versions": ["0.9.0", "0.10.0"],
        "text": "lora",
    },
    {
        "record_id": "release:v0.10.1",
        "source_type": "release_notes",
        "title": "v0.10.1",
        "versions": [],
        "text": "fix x",
    },
    {"record_id": "issue:5", "source_type": "issue", "title": "Crash", "versions": [], "text": "crash"},
]


def test_parse_selection_orders_dedupes_and_bounds():
    assert parse_selection("SELECTED: 3, 1, 3, 9", 4) == [3, 1]
    assert parse_selection("**Selected:** none", 4) == []
    assert parse_selection("I pick 2", 4) is None


def test_candidate_block_shows_kind_versions_and_fix():
    b = candidate_block(2, CHUNKS[2], "crash", 600, ["0.10.1"])
    assert b.startswith("[2] (thread) Crash — fixed in 0.10.1")
    assert "docs for 0.9.0–0.10.0" in candidate_block(1, CHUNKS[0], "q", 600, [])


def test_select_sources_maps_numbers_to_pool_indices(tmp_path):
    llm = CachedLLM(FakeSelector("SELECTED: 2, 1"), tmp_path)
    picked, meta = select_sources("q", "0.9.0", [2, 0, 1], CHUNKS, lambda r: [], llm, 100, 600)
    assert picked == [0, 2] and meta["selected"] == [2, 1] and meta["cache_key"]
    picked, meta = select_sources(
        "q", None, [2, 0], CHUNKS, lambda r: [], CachedLLM(FakeSelector("hm"), tmp_path / "b"), 100, 600
    )
    assert picked == [] and not meta["parsed"]
