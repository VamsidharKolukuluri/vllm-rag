"""Model audit of the labels: reply parsing, source excerpts, and filling the audit columns."""

from vllm_rag.evals.audit_llm import audit_prompt, audit_row, excerpt, parse_audit
from vllm_rag.llm import CachedLLM, LLMResponse


class FakeAuditor:
    def __init__(self, reply):
        self.reply, self.calls = reply, 0

    def identity(self):
        return {"backend": "fake", "model": "auditor-1"}

    def complete(self, req):
        self.calls += 1
        return LLMResponse(text=self.reply, model="auditor-1", stop_reason="end_turn")


ROW = {
    "id": "issue:1",
    "title": "Crash with fp8 on 0.8.5",
    "question": "It crashes.",
    "accepted_answer": "Fixed in v0.10.1.",
    "model_answerable": "y",
    "model_gold_sources": "release:v0.10.1 | v0.10.1",
    "model_gold_answer": "Upgrade to v0.10.1.",
    "model_applies_to_versions": "<0.10.1",
    "model_notes": "",
    "agree_answerable_y_n": "",
    "agree_sources_y_partial_n": "",
    "agree_answer_y_n": "",
    "reviewer_comment": "",
}
SOURCES = {"release:v0.10.1": {"body": "- Fix fp8 crash (#1)\n- Other change"}}


def test_parse_audit_needs_all_three_fields():
    reply = "AGREE_ANSWERABLE: y\nAGREE_SOURCES: Partial\n**AGREE_ANSWER:** n\nCOMMENT: wrong release."
    assert parse_audit(reply) == {
        "answerable": "y",
        "sources": "partial",
        "answer": "n",
        "comment": "wrong release.",
    }
    assert parse_audit("ANSWERABLE: y\nSOURCES: maybe\nANSWER: y") is None


def test_excerpt_keeps_short_bodies_and_finds_matching_lines():
    assert excerpt("short", "x") == "short"
    body = "\n".join(f"unrelated line {i}" for i in range(500)) + "\nfix fp8 crash here\n"
    out = excerpt(body, "fp8 crash", limit=200)
    assert "fix fp8 crash here" in out and len(out) < 300


def test_prompt_shows_labels_and_source_excerpts():
    p = audit_prompt(ROW, SOURCES)
    assert "gold answer: Upgrade to v0.10.1." in p and "Fix fp8 crash (#1)" in p
    assert "fixed in: (unknown)" in p
    issue = {
        "metadata": {
            "fixed_in": ["0.10.1"],
            "linked_prs": [{"number": 7, "title": "Fix fp8", "fixed_in": "0.10.1"}],
        }
    }
    assert 'PR #7 "Fix fp8" (shipped in 0.10.1)' in audit_prompt(ROW, {**SOURCES, "issue:1": issue})
    assert "(not found" in audit_prompt({**ROW, "model_gold_sources": "issue:9 | ?"}, SOURCES)


def test_audit_row_fills_the_reviewer_columns(tmp_path):
    inner = FakeAuditor("ANSWERABLE: y\nSOURCES: y\nANSWER: na\nCOMMENT: fine.")
    filled, log = audit_row(ROW, SOURCES, CachedLLM(inner, tmp_path), 1000)
    assert filled["agree_answerable_y_n"] == "y" and filled["agree_sources_y_partial_n"] == "y"
    assert filled["agree_answer_y_n"] == "" and filled["reviewer_comment"] == "fine."
    assert log["parsed"] and log["llm"]["cache_key"]
    bad, log = audit_row(ROW, SOURCES, CachedLLM(FakeAuditor("looks fine"), tmp_path / "b"), 1000)
    assert not log["parsed"] and bad["agree_answerable_y_n"] == ""


def test_excerpt_of_one_long_line_is_truncated_not_empty():
    assert excerpt("x" * 5000, "q", limit=100) == "x" * 100


def test_load_sources_picks_the_numerically_newest_docs_version(tmp_path):
    import json

    from vllm_rag.evals.audit_llm import load_sources

    docs = [
        {"id": "docs:a@1", "metadata": {"path": "docs/a.md"}, "versions": ["0.32.0"], "body": "new"},
        {"id": "docs:a@2", "metadata": {"path": "docs/a.md"}, "versions": ["0.9.2"], "body": "old"},
    ]
    (tmp_path / "docs.jsonl").write_text("".join(json.dumps(d) + "\n" for d in docs))
    for name in ("issues", "discussions", "release_notes"):
        (tmp_path / f"{name}.jsonl").write_text("")
    assert load_sources(tmp_path)["docs/a.md"]["body"] == "new"
