import csv

from vllm_rag.evals.datasets import LABEL_FIELDS, SHEET_FIELDS, _sheet_has_labels, write_label_sheet
from vllm_rag.evals.labels import format_candidates, gold_groups, import_labels, parse_sources, read_sheet

DOC_PATHS = {"docs/serving/lora.md", "docs/getting_started/installation/README.md"}
RECORDS = {"issue:7", "discussion:9", "release:v0.30.0"}


def resolve(url_path):
    return ("serving/lora.md", "exact") if url_path.startswith("serving/lora") else (None, "unmapped")


def parse(text, candidates=None):
    return parse_sources(text, candidates or {}, DOC_PATHS, RECORDS, resolve)


def test_parse_sources_accepts_every_token_form():
    paths, records, errors = parse(
        "c1; docs/getting_started/installation/README.md,\n"
        "https://github.com/vllm-project/vllm/issues/7 ; "
        "https://github.com/vllm-project/vllm/releases/tag/v0.30.0;"
        "https://docs.vllm.ai/en/latest/serving/lora.html; discussion:9",
        {"c1": "docs/serving/lora.md"},
    )
    assert errors == []
    assert paths == ["docs/getting_started/installation/README.md", "docs/serving/lora.md"]
    assert records == ["discussion:9", "issue:7", "release:v0.30.0"]


def test_parse_sources_reports_bad_tokens():
    _, _, errors = parse("c4; issue:999; https://github.com/vllm-project/vllm/pull/5; docs/nope.md; hello")
    assert len(errors) == 5
    assert "no such candidate" in errors[0] and "no such record" in errors[1] and "PRs" in errors[2]


def test_candidates_list_is_grouped_and_alphabetical_not_ranked():
    text = format_candidates(
        {
            "release_notes": {"release:v0.30.0": "v0.30.0"},
            "threads": {"issue:7": "[Bug]: B", "discussion:9": "A thing"},
            "docs": {"docs/serving/lora.md": "LoRA Adapters"},
        }
    )
    assert text.splitlines() == [
        "c1 docs/serving/lora.md | LoRA Adapters",
        "c2 discussion:9 | A thing",
        "c3 issue:7 | [Bug]: B",
        "c4 release:v0.30.0 | v0.30.0",
    ]


def sheet_row(id_, **labels):
    row = dict.fromkeys(SHEET_FIELDS, "")
    row.update(id=id_, url=f"u/{id_}", stratum="usage|high|ver", candidates="c1 docs/serving/lora.md | LoRA")
    row.update(labels)
    return row


def test_import_labels_round_trip_and_validation():
    questions = {
        f"issue:{n}": {"id": f"issue:{n}", "title": f"T{n}", "question": "q", "detected_version": None}
        for n in (1, 2, 3, 4, 5)
    }
    rows = [
        sheet_row("issue:1", answerable_y_n="Y", gold_sources="c1", applies_to_versions=">=0.29.0, 0.30.0"),
        sheet_row("issue:2", answerable_y_n="n", notes="needs a GPU repro"),
        sheet_row("issue:3"),  # not labelled yet
        sheet_row("issue:4", answerable_y_n="y"),  # answerable but no source
        sheet_row("issue:5", answerable_y_n="maybe", gold_sources="issue:7", applies_to_versions="latest"),
    ]
    items, result = import_labels(rows, questions, DOC_PATHS, RECORDS, resolve, 1000)
    assert result["report"] == {"rows": 5, "unlabelled": 1, "answerable": 1, "unanswerable": 1, "errors": 2}
    assert set(result["errors"]) == {"issue:4", "issue:5"} and len(result["errors"]["issue:5"]) == 2
    one, two = items
    assert one["id"] == "hand_labelled:issue:1" and one["exclude"] == ["issue:1"]
    assert one["gold"] == {"paths": ["docs/serving/lora.md"], "records": []}
    assert one["applies_to_versions"] == [">=0.29.0", "0.30.0"] and one["query"] == "T1\n\nq"
    assert two["answerable"] is False and two["gold"] == {"paths": [], "records": []}


def test_gold_groups_union_threads():
    assert gold_groups({"paths": ["docs/a.md"], "records": ["issue:1"]}) == {"docs", "issue", "discussion"}
    assert gold_groups({"paths": [], "records": ["release:v0.30.0"]}) == {"release_notes"}


def test_build_sets_never_overwrites_a_labelled_sheet(tmp_path):
    path = tmp_path / "label_sheet.csv"
    write_label_sheet([sheet_row("issue:1", candidates="")], path)
    assert not _sheet_has_labels(path)
    write_label_sheet([sheet_row("issue:1")], path)
    assert _sheet_has_labels(path)  # labels may refer to candidates by number
    write_label_sheet([sheet_row("issue:1", gold_answer="use --enable-lora")], path)
    assert _sheet_has_labels(path)
    assert read_sheet(path)[0]["gold_answer"] == "use --enable-lora"
    with path.open() as f:
        assert set(LABEL_FIELDS) <= set(csv.DictReader(f).fieldnames)


def test_verify_against_reference():
    from vllm_rag.evals.compare import verify_against_reference

    def summary(mrr, split="all", sha="a"):
        agg = {"n": 3, "mrr@10": {"mean": mrr, "ci95": [0, 1]}}
        return {"split": split, "sets": {"s": {"file_sha256": sha, "results": {"bm25|mixed": agg}}}}

    ref = summary(0.5)
    assert verify_against_reference(summary(0.505), ref, 0.01)["ok"]
    bad = verify_against_reference(summary(0.53, sha="b"), ref, 0.01)
    assert not bad["ok"] and bad["eval_sets_differ"] == ["s"] and bad["metrics_checked"] == 1
    assert "split differs" in verify_against_reference(summary(0.5, "dev"), ref, 0.01)["failures"][0]
