"""LLM judge: verdict parsing, which items get judged, kappa, and the blind grading sheet."""

import math

from vllm_rag.evals.judge import (
    build_judge_sheet,
    cohen_kappa,
    judge_agreement,
    judge_item,
    judge_prompt,
    parse_verdict,
)
from vllm_rag.llm import CachedLLM, LLMResponse


class FakeJudge:
    def __init__(self, reply="VERDICT: partial\nREASON: right cause, no release."):
        self.reply, self.calls, self.model = reply, 0, "judge-1"

    def identity(self):
        return {"backend": "fake", "model": self.model}

    def complete(self, req):
        self.calls += 1
        return LLMResponse(text=self.reply, model=self.model, stop_reason="end_turn")


ITEM = {"id": "a", "query": "Crash on 0.8.5", "answerable": True, "answer": "Fixed in v0.10.1; upgrade."}
ROW = {"id": "a", "abstained": False, "answer": "Upgrade to v0.10.1 [7]."}


def test_parse_verdict_tolerates_formatting():
    assert parse_verdict("VERDICT: correct\nREASON: same fix") == "correct"
    assert parse_verdict("**Verdict:** Incorrect\nREASON: x") == "incorrect"
    assert parse_verdict("The answer is partially correct.") is None  # no verdict line


def test_judge_item_scores_and_skips(tmp_path):
    inner = FakeJudge()
    llm = CachedLLM(inner, tmp_path)
    j = judge_item(ITEM, ROW, llm, 1000)
    assert j["verdict"] == "partial" and j["score"] == 0.5 and j["llm"]["cache_key"]
    # abstaining on an answerable question scores 0 without a judge call
    assert judge_item(ITEM, {**ROW, "abstained": True}, llm, 1000)["score"] == 0.0
    # unanswerable questions aren't judged
    assert judge_item({**ITEM, "answerable": False}, ROW, llm, 1000)["score"] is None
    assert inner.calls == 1


def test_judge_prompt_holds_reference_and_candidate_but_not_sources():
    p = judge_prompt("q?", "ref fix", "cand fix [2]")
    assert "Reference answer:\nref fix" in p and "Candidate answer:\ncand fix [2]" in p


def test_cohen_kappa_known_values():
    labels = ["incorrect", "partial", "correct"]
    a = ["correct", "correct", "incorrect", "incorrect"]
    b = ["correct", "incorrect", "incorrect", "incorrect"]
    assert math.isclose(cohen_kappa(a, b, labels), 0.5)
    assert cohen_kappa(a, a, labels) == 1.0
    # linear weights: partial vs correct costs half as much as incorrect vs correct
    near = cohen_kappa(["correct", "incorrect"], ["partial", "incorrect"], labels, weighted=True)
    far = cohen_kappa(["correct", "incorrect"], ["incorrect", "incorrect"], labels, weighted=True)
    assert near > far


def test_agreement_uses_only_graded_rows_and_applies_the_bar():
    sheet = [
        {"id": f"i{k}", "human_verdict": v} for k, v in enumerate(["correct", "incorrect", "", "partial"] * 5)
    ]
    verdicts = {r["id"]: (r["human_verdict"] or "correct") for r in sheet}
    res = judge_agreement(sheet, verdicts, seed=1)
    assert res["n"] == 15 and res["kappa"] == 1.0 and res["trusted"]
    flipped = {k: {"correct": "incorrect", "incorrect": "correct"}.get(v, v) for k, v in verdicts.items()}
    assert not judge_agreement(sheet, flipped, seed=1)["trusted"]


def test_sheet_is_blind_seeded_and_answered_answerable_only():
    items = {f"i{k}": {"query": f"q{k}", "answerable": k % 3 != 0, "answer": f"g{k}"} for k in range(30)}
    rows = [{"id": f"i{k}", "abstained": k % 5 == 0, "answer": f"a{k}"} for k in range(30)]
    s1 = build_judge_sheet(items, rows, 8, seed=7)
    assert s1 == build_judge_sheet(items, rows, 8, seed=7) and len(s1) == 8
    for r in s1:
        k = int(r["id"][1:])
        assert k % 3 != 0 and k % 5 != 0 and r["human_verdict"] == ""
    assert set(s1[0]) == {
        "id",
        "question",
        "reference_answer",
        "candidate_answer",
        "human_verdict",
        "comment",
    }
