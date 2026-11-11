import random

from vllm_rag.evals.datasets import (
    build_docs_link,
    build_engine_args_version,
    build_label_sheet,
    build_release_lookup,
    docs_path_resolver,
    engine_arg_defaults,
    load_redirects,
)
from vllm_rag.evals.metrics import aggregate, bootstrap_ci, collapse_to_records, score_item
from vllm_rag.rag.indexes import rrf

PATHS = {
    "README.md",
    "getting_started/installation/README.md",
    "usage/troubleshooting.md",
    "a/lora.md",
    "b/lora.md",
    "serving/online_serving/README.md",
    "configuration/engine_args.md",
}


def test_docs_path_resolver_methods():
    resolve = docs_path_resolver(
        PATHS, {"serving/openai_compatible_server.md": "serving/online_serving/README.md"}
    )
    assert resolve("getting_started/installation/") == ("getting_started/installation/README.md", "exact")
    assert resolve("usage/troubleshooting.html") == ("usage/troubleshooting.md", "exact")
    assert resolve("serving/openai_compatible_server") == ("serving/online_serving/README.md", "redirect")
    assert resolve("models/engine_args") == ("configuration/engine_args.md", "unique_filename")
    assert resolve("features/lora") == (None, "unmapped")  # two lora.md pages: ambiguous, not guessed
    assert resolve("") == ("README.md", "exact")


def test_load_redirects_tolerates_mkdocs_tags():
    yml = "site_name: x\nplugins:\n  - api-autonav:\n      exclude: [!ENV [X, 'y']]\n  - redirects:\n      redirect_maps:\n        a.md: b.md\n"
    assert load_redirects(yml) == {"a.md": "b.md"}


def thread(rid, answer, title="[Usage]: how?", question="q"):
    return {
        "id": rid,
        "title": title,
        "versions": ["0.30.0"],
        "url": "u",
        "metadata": {"question": question, "answer": {"body": answer}},
    }


def test_docs_link_items_exclude_own_record():
    docs = [{"metadata": {"path": f"docs/{p}"}} for p in PATHS]
    threads = [
        thread("issue:1", "See https://docs.vllm.ai/en/latest/usage/troubleshooting.html#oom"),
        thread("issue:2", "no links here"),
        thread("issue:3", "https://docs.vllm.ai/en/latest/features/lora/ is ambiguous"),
    ]
    items, stats = build_docs_link(threads, docs, {}, 1500)
    assert [i["id"] for i in items] == ["docs_link:issue:1"]
    assert items[0]["gold"]["paths"] == ["docs/usage/troubleshooting.md"] and items[0]["exclude"] == [
        "issue:1"
    ]
    assert stats["links_unmapped"] == 1


EA = "## ModelConfig\n\n#### `--max-model-len`\n\nhelp\n\n- Default: `{d}`\n\n#### `--seed`\n\nseed\n\n- Default: `0`\n{extra}"


def ea_doc(rid, version, default, extra=""):
    return {
        "id": rid,
        "versions": [version],
        "body": EA.format(d=default, extra=extra),
        "metadata": {"path": "docs/configuration/engine_args.md", "generated_reconstructed": ["engine-args"]},
    }


def test_engine_arg_defaults_parse():
    assert engine_arg_defaults(EA.format(d="None", extra="")) == {"--max-model-len": "None", "--seed": "0"}


def test_engine_args_version_items():
    docs = [
        ea_doc("e1", "0.30.0", "None"),
        ea_doc("e2", "0.31.0", "8192", "\n#### `--new-flag`\n\nnew\n"),
    ]
    items, stats = build_engine_args_version(docs, random.Random(0), None)
    by_id = {i["id"]: i for i in items}
    assert by_id["engine_args_version:default_changed:--max-model-len@0.31.0"]["answer"] == "8192"
    assert by_id["engine_args_version:default_changed:--max-model-len@0.30.0"]["gold"]["records"] == ["e1"]
    added = by_id["engine_args_version:flag_added:--new-flag@0.31.0"]
    assert added["answer"] == "0.31.0" and added["gold"]["records"] == ["e2"]
    assert not any("--seed" in i["id"] for i in items)  # unchanged default: not version-sensitive
    assert stats["flags_default_changed"] == 1 and stats["flags_added_after_first_pin"] == 1


def test_release_lookup_only_uses_lines_unique_to_one_release():
    rel = lambda rid, v, body: {"id": rid, "versions": [v], "body": body}  # noqa: E731
    releases = [
        rel(
            "release:v1",
            "1.0.0",
            "* [Core] A change that only shipped in one release (#1)\n* Shared line appearing twice in notes (#2)",
        ),
        rel("release:v2", "2.0.0", "* Shared line appearing twice in notes (#2)"),
    ]
    items, _ = build_release_lookup(releases, random.Random(0), None)
    assert [(i["gold"]["records"], i["answer"]) for i in items] == [(["release:v1"], "1.0.0")]
    assert "(#1)" not in items[0]["query"]


def test_label_sheet_is_stratified_and_sized():
    rows = [
        {
            "id": f"issue:{i}",
            "url": "u",
            "title": f"[{'Bug' if i % 3 else 'Usage'}]: t{i}",
            "question": "q",
            "accepted_answer": {"body": "a", "role": "maintainer"},
            "answer_confidence": ["high", "low"][i % 2],
            "linked_prs": [],
            "detected_version": "0.30.0" if i % 4 else None,
            "fixed_in": [],
        }
        for i in range(400)
    ]
    sheet = build_label_sheet(rows, 50, random.Random(1))
    assert len(sheet) == 50 and len({r["stratum"] for r in sheet}) == 6  # nover only occurs with high
    assert sheet == build_label_sheet(rows, 50, random.Random(1))  # deterministic for a seed
    assert all(r["gold_answer"] == "" for r in sheet)


# ------------------------------------------------------------------ metrics

CHUNKS = [
    {"record_id": "a", "path": None},
    {"record_id": "a", "path": None},
    {"record_id": "docs:ea@v31", "path": "docs/configuration/engine_args.md"},
    {"record_id": "docs:ea@v30", "path": "docs/configuration/engine_args.md"},
    {"record_id": "b", "path": "docs/x.md"},
]


def test_collapse_and_score():
    top = collapse_to_records([0, 1, 2, 4, 3], CHUNKS, 10)
    assert top == [0, 2, 4, 3]
    item = {"set": "engine_args_version", "gold": {"records": ["docs:ea@v30"], "paths": []}}
    m = score_item(collapse_to_records([2, 3], CHUNKS, 10), CHUNKS, item)
    assert m["recall@1"] == 0.0 and m["recall@3"] == 1.0 and m["mrr@10"] == 0.5
    assert m["wrong_version@1"] == 1.0
    path_item = {"set": "docs_link", "gold": {"records": [], "paths": ["docs/x.md"]}}
    assert score_item(top, CHUNKS, path_item)["mrr@10"] == 1 / 3


def test_rrf_and_bootstrap():
    fused = rrf([[(1, 9.0), (2, 8.0)], [(2, 0.9), (3, 0.8)]], 10, 60)
    assert [i for i, _ in fused] == [2, 1, 3]
    assert bootstrap_ci([1.0] * 10, 0) == (1.0, 1.0)
    lo, hi = bootstrap_ci([0.0, 1.0] * 20, 0)
    assert lo < 0.5 < hi
    agg = aggregate([{"recall@1": 1.0}, {"recall@1": 0.0}], 0)
    assert agg["n"] == 2 and agg["recall@1"]["mean"] == 0.5


def test_weighted_rrf_and_split():
    from vllm_rag.evals.runner import in_split

    a, b = [(1, 9.0), (2, 8.0)], [(2, 0.9), (1, 0.8)]
    assert [i for i, _ in rrf([a, b], 10, 60)] == [1, 2]  # tie on score -> lower index
    assert [i for i, _ in rrf([a, b], 10, 60, [1.0, 3.0])] == [2, 1]  # dense weighted up
    ids = [f"docs_link:issue:{i}" for i in range(400)]
    dev = [i for i in ids if in_split(i, "dev")]
    test = [i for i in ids if in_split(i, "test")]
    assert set(dev).isdisjoint(test) and len(dev) + len(test) == 400 and 150 < len(dev) < 250
    assert all(in_split(i, "all") for i in ids)
