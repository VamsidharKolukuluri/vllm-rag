import math

from vllm_rag.rag.chunking import chunk_record, clip_tokens, pack, sections, split_blocks
from vllm_rag.rag.config import ChunkingConfig


def ntok(text: str) -> int:
    """Stand-in for the bge tokenizer: ~3 chars/token, like this corpus."""
    return math.ceil(len(text) / 3) + 2


CFG = ChunkingConfig(max_tokens=120, min_tokens=20, qa_answer_tokens=40, max_chunks_per_record=3)


def doc(body: str, **kw) -> dict:
    return {
        "id": "docs:x.md@abc",
        "source_type": "docs",
        "title": "Engine Arguments",
        "body": body,
        "versions": ["0.31.0"],
        "url": "u",
        "metadata": {"path": "docs/x.md"},
        **kw,
    }


def test_sections_track_breadcrumbs_and_ignore_headings_in_code():
    md = "# Engine Arguments\n\nintro\n\n## ModelConfig\n\n#### `--model`\n\nname\n\n```bash\n# not a heading\n```\n\n## CacheConfig\n\ntext"
    got = sections(md)
    assert [crumbs for crumbs, _ in got] == [
        ["Engine Arguments"],
        ["Engine Arguments", "ModelConfig", "--model"],
        ["Engine Arguments", "CacheConfig"],
    ]
    assert "# not a heading" in got[1][1]


def test_split_blocks_keeps_code_fences_whole():
    blocks = split_blocks("para one\n\n```python\na = 1\n\nb = 2\n```\n\npara two")
    assert blocks == ["para one", "```python\na = 1\n\nb = 2\n```", "para two"]


def test_pack_respects_token_limit_including_oversize_lines():
    blocks = ["word " * 50, "x" * 2000, "short"]
    pieces = pack(blocks, 120, ntok)
    assert all(ntok(p) <= 120 for p in pieces)
    assert "".join(pieces).replace("\n", "").count("x") == 2000  # nothing dropped


def test_docs_chunks_one_per_section_with_breadcrumb():
    body = "# Engine Arguments\n\n## ModelConfig\n\n" + "".join(
        f"#### `--flag-{i}`\n\n" + f"Help text for flag {i}. " * 8 + "\n\n" for i in range(3)
    )
    chunks = chunk_record(doc(body), CFG, ntok)
    assert [c.heading for c in chunks] == [f"Engine Arguments > ModelConfig > --flag-{i}" for i in range(3)]
    assert chunks[0].text.startswith("Engine Arguments > ModelConfig > --flag-0\n\nHelp text for flag 0.")
    assert all(c.n_tokens <= CFG.max_tokens for c in chunks)
    assert [c.chunk_id for c in chunks] == ["docs:x.md@abc#000", "docs:x.md@abc#001", "docs:x.md@abc#002"]


def test_small_sections_merge_forward_keeping_their_heading():
    body = "## Tiny\n\nok\n\n## Big\n\n" + "Substantial content here. " * 10
    chunks = chunk_record(doc(body), CFG, ntok)
    assert len(chunks) == 1 and "**Tiny**\n\nok" in chunks[0].text and chunks[0].heading.endswith("Big")


def test_issue_qa_card_and_capped_thread():
    rec = {
        "id": "issue:1",
        "source_type": "issue",
        "title": "[Bug]: OOM with --max-model-len",
        "body": "question body\n\n" + "\n\n".join("comment " * 40 for _ in range(10)),
        "versions": ["0.30.0"],
        "url": "u",
        "metadata": {
            "question": "It OOMs. " * 100,
            "answer": {"role": "maintainer", "body": "Lower --gpu-memory-utilization. " * 20},
            "linked_prs": [{"number": 7, "title": "Fix OOM", "fixed_in": "0.31.0"}],
            "answer_confidence": "high",
        },
    }
    chunks = chunk_record(rec, CFG, ntok)
    card = chunks[0]
    assert card.kind == "qa" and card.n_tokens <= CFG.max_tokens
    assert card.text.startswith("[Bug]: OOM with --max-model-len\n\nReported on vLLM 0.30.0\n\nQuestion:\n")
    assert "Answer (maintainer):" in card.text and "Fixed by #7: Fix OOM (released in v0.31.0)" in card.text
    assert [c.kind for c in chunks[1:]] == ["thread"] * 3  # capped by max_chunks_per_record
    assert card.answer_confidence == "high"


def test_clip_tokens():
    assert clip_tokens("short", 10, ntok) == "short"
    clipped = clip_tokens("a" * 300, 20, ntok)
    assert ntok(clipped) <= 20 and clipped.endswith("…")


def test_experiment_config_inherits_base(tmp_path):
    from vllm_rag.rag.config import load_rag_config

    (tmp_path / "base.yaml").write_text(
        "corpus_dir: c\nindex_dir: i\neval_dir: e\nchunking: {max_tokens: 480, min_tokens: 60}\n"
        "embedding: {model: m, revision: r}\nretrieval: {}\nevals: {sets: {}}\n"
    )
    (tmp_path / "exp.yaml").write_text(
        "base: base.yaml\nindex_dir: i2\nchunking: {max_tokens_by_source: {release_notes: 128}}\n"
    )
    base, exp = load_rag_config(tmp_path / "base.yaml"), load_rag_config(tmp_path / "exp.yaml")
    assert str(exp.index_dir) == "i2" and exp.chunking.max_tokens == 480  # deep merge keeps siblings
    assert exp.chunking.max_tokens_by_source == {"release_notes": 128}
    assert exp.config_sha256 != base.config_sha256


def test_per_source_token_budget():
    rec = doc("## A\n\n" + "\n\n".join(f"* change number {i} in this release (#{i})" for i in range(40)))
    rec["source_type"] = "release_notes"
    fine = ChunkingConfig(max_tokens=120, min_tokens=5, max_tokens_by_source={"release_notes": 40})
    assert all(c.n_tokens <= 40 for c in chunk_record(rec, fine, ntok))
    assert len(chunk_record(rec, fine, ntok)) > len(chunk_record(rec, CFG, ntok))
