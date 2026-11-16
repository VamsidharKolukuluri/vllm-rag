"""Blind adjudication of label fixes: reply parsing, A/B blinding, and the apply/keep mapping."""

from vllm_rag.evals.adjudicate import adjudicate, adjudicate_prompt, parse_choice, proposed_first
from vllm_rag.llm import LLMResponse

CURRENT = {
    "id": "issue:1",
    "title": "Crash with fp8 on 0.8.5",
    "question": "It crashes.",
    "accepted_answer": "Can't reproduce on main.",
    "model_answerable": "y",
    "model_gold_sources": "release:v0.10.1 | v0.10.1",
    "model_gold_answer": "Upgrade to v0.10.1.",
}
PROPOSED = {**CURRENT, "model_answerable": "n", "model_gold_sources": "", "model_gold_answer": ""}
SOURCES = {"release:v0.10.1": {"body": "- Fix fp8 crash (#1)\n- Other change"}}


class FakeJudge:
    def __init__(self, reply):
        self.reply = reply

    def identity(self):
        return {"backend": "fake", "model": "adjudicator-1"}

    def complete(self, req):
        return LLMResponse(text=self.reply, model="adjudicator-1", stop_reason="end_turn")


def test_parse_choice():
    assert parse_choice("**CHOICE:** b\nREASON: the thread never resolved it.") == (
        "B",
        "the thread never resolved it.",
    )
    assert parse_choice("CHOICE: unsure\nREASON: x")[0] == "UNSURE"
    assert parse_choice("I prefer A.") is None


def test_prompt_is_blind_and_order_is_seeded():
    p = adjudicate_prompt(CURRENT, PROPOSED, SOURCES, seed=0)
    assert "propos" not in p.lower() and "current" not in p.lower()
    assert "Fix fp8 crash (#1)" in p
    first = proposed_first("issue:1", 0)
    a_block = p.split("Labelling A:")[1].split("Labelling B:")[0]
    assert ("answerable: n" in a_block) == first
    assert proposed_first("issue:1", 0) == first  # replays


def test_choice_maps_to_decision_through_the_shuffle():
    first = proposed_first("issue:1", 0)
    pick_proposed = "A" if first else "B"
    pick_current = "B" if first else "A"
    out = adjudicate(CURRENT, PROPOSED, SOURCES, FakeJudge(f"CHOICE: {pick_proposed}\nREASON: r"), 100, 0)
    assert (out["picked"], out["decision"]) == ("proposed", "apply")
    out = adjudicate(CURRENT, PROPOSED, SOURCES, FakeJudge(f"CHOICE: {pick_current}\nREASON: r"), 100, 0)
    assert (out["picked"], out["decision"]) == ("current", "keep")
    for reply in ("CHOICE: UNSURE\nREASON: r", "no idea"):
        out = adjudicate(CURRENT, PROPOSED, SOURCES, FakeJudge(reply), 100, 0)
        assert (out["picked"], out["decision"]) == ("unsure", "keep")
    assert adjudicate(CURRENT, PROPOSED, SOURCES, FakeJudge("no idea"), 100, 0)["parsed"] is False


def test_unanswerable_labelling_hides_a_stale_gold_answer():
    stale = {**PROPOSED, "model_gold_answer": "Upgrade to v0.10.1."}
    p = adjudicate_prompt(CURRENT, stale, SOURCES, seed=0)
    tail = p.split("Labelling A:" if proposed_first("issue:1", 0) else "Labelling B:")[1]
    n_block = tail.split("Labelling B:")[0].split("---")[0]
    assert "not used for unanswerable items" in n_block and "Upgrade" not in n_block


def test_labelling_text_ignores_fields_the_prompt_does_not_show():
    from vllm_rag.evals.adjudicate import _labelling

    assert _labelling("X", CURRENT) == _labelling("X", {**CURRENT, "model_notes": "changed"})
    assert _labelling("X", CURRENT) != _labelling("X", PROPOSED)
