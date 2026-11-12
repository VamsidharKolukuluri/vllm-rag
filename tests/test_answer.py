"""Answer layer: prompts, citation/abstention parsing, and the deterministic answer metrics."""

import json

from vllm_rag.evals.answers import compare_answer_runs, score_answer, vllm_versions
from vllm_rag.rag.answer import Source, build_prompt, is_abstention, parse_citations


def _src(n, source_type="issue", record_id="issue:1", path=None, versions=(), fixed_in=(), text="body"):
    return Source(
        n=n,
        record_id=record_id,
        chunk_id=f"{record_id}#000",
        source_type=source_type,
        title=f"title {n}",
        url=f"https://example/{n}",
        path=path,
        versions=list(versions),
        fixed_in=list(fixed_in),
        text=text,
    )


def test_parse_citations_forms_and_order():
    assert parse_citations("A [2]. B [1][3], C [1, 4], D [5-7].") == [2, 1, 3, 4, 5, 6, 7]
    assert parse_citations("index x[0] and y[1] are code, not citations") == []


def test_abstention_marker_anywhere_at_line_start_or_empty():
    assert is_abstention("INSUFFICIENT_CONTEXT: nothing on Whisper")
    assert is_abstention("The sources don't cover this.\n\n**INSUFFICIENT_CONTEXT**: missing")
    assert is_abstention("   ")
    assert not is_abstention("Set --enforce-eager [1]. Not INSUFFICIENT_CONTEXT at all.")


def test_versioned_prompt_carries_versions_and_fix_release():
    sources = [
        _src(1, "docs", "docs:a.md@x", "docs/a.md", versions=["0.29.0", "0.30.0"]),
        _src(2, "issue", "issue:9", versions=["0.9.0"], fixed_in=["0.9.1"]),
        _src(3, "release_notes", "release:v0.9.1", versions=["0.9.1"]),
    ]
    system, user = build_prompt("Why does it crash?", sources, "0.9.0", "versioned")
    assert "upgrad" in system
    assert "Docs for vLLM 0.29.0–0.30.0" in user
    assert "Reported on vLLM 0.9.0; fix released in v0.9.1" in user
    assert "Release v0.9.1" in user
    assert "User's vLLM version: 0.9.0" in user
    _, naive = build_prompt("Why does it crash?", sources, "0.9.0", "naive")
    assert "fix released" not in naive and "User's vLLM version" not in naive
    assert "[2] GitHub issue: title 2" in naive  # same sources, same numbering


def test_vllm_versions_ignores_settings_and_other_packages():
    text = "Upgrade to v0.10.1; set --gpu-memory-utilization 0.95 (torch 2.7.0, CUDA 12.8) on vLLM 0.9."
    assert vllm_versions(text) == {"0.10.1", "0.9"}


ITEM = {
    "id": "labelled:issue:5",
    "query": "Crash on vLLM 0.9.0",
    "answerable": True,
    "answer": "Fixed in 0.9.1 by #123; upgrade.",
    "gold": {"paths": [], "records": ["issue:9"]},
}


def _ans(text, citations, sources, abstained=False, invalid=()):
    return {
        "text": text,
        "abstained": abstained,
        "citations": citations,
        "invalid_citations": list(invalid),
        "sources": [
            {
                "n": s.n,
                "record_id": s.record_id,
                "path": s.path,
                "versions": s.versions,
                "fixed_in": s.fixed_in,
                "text": s.text,
            }
            for s in sources
        ],
    }


def test_score_answer_good_answer():
    sources = [_src(1, record_id="issue:7"), _src(2, record_id="issue:9", fixed_in=["0.9.1"])]
    m = score_answer(ITEM, _ans("Upgrade to v0.9.1 [2].", [2], sources))
    assert m["abstain_correct"] == 1.0 and m["abstained_answerable"] == 0.0
    assert m["gold_in_context"] == m["cited_gold"] == m["cited_gold_given_context"] == 1.0
    assert m["version_hit"] == 1.0 and m["citation_valid"] == 1.0 and m["unsupported_version"] == 0.0
    assert m["abstained_unanswerable"] is None


def test_score_answer_flags_invented_version_and_uncited_gold():
    sources = [_src(1, record_id="issue:7"), _src(2, record_id="issue:9")]
    m = score_answer(ITEM, _ans("It was fixed in v0.12.0 [1].", [1], sources))
    assert m["cited_gold"] == 0.0 and m["cited_gold_given_context"] == 0.0
    assert m["version_hit"] == 0.0 and m["unsupported_version"] == 1.0


def test_score_answer_abstention_on_unanswerable():
    item = {**ITEM, "answerable": False, "gold": {"paths": [], "records": []}, "answer": ""}
    m = score_answer(item, _ans("INSUFFICIENT_CONTEXT: x", [], [_src(1)], abstained=True))
    assert m["abstain_correct"] == 1.0 and m["abstained_unanswerable"] == 1.0
    assert m["citation_valid"] is None and m["cited_gold"] is None


def test_compare_answer_runs_pairs_items(tmp_path):
    def write(name, hits):
        d = tmp_path / name
        d.mkdir()
        rows = [
            {"id": f"i{i}", "metrics": {"abstain_correct": h, "cited_gold": None}} for i, h in enumerate(hits)
        ]
        (d / "per_item.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))

    write("a", [0.0] * 20)
    write("b", [1.0] * 20)
    md = compare_answer_runs(tmp_path, "a", "b", seed=1)
    assert "| abstention correct (all) | 20 | **+1.000" in md
    assert "cited a gold source, on answerable" not in md  # no item has a value


def test_strict_prompt_extends_versioned_only_in_the_system_prompt():
    sources = [_src(1, versions=["0.9.0"], fixed_in=["0.9.1"])]
    s_sys, s_user = build_prompt("q", sources, "0.9.0", "strict")
    v_sys, v_user = build_prompt("q", sources, "0.9.0", "versioned")
    assert s_user == v_user and s_sys.startswith(v_sys) and "similar error" in s_sys
