# Labelling guide

`data/eval/label_sheet.csv` holds 250 real questions: GitHub issues and discussions created
after the eval cutoff (2025-06-01), sampled across strata of topic × answer confidence ×
"names a version". Once labelled, they become the **`labelled`** eval set: the held-out
real-question test that settles the decisions the synthetic sets can't (see
`docs/experiments.md`, EXP-2 and EXP-5). In Phase 3 it also grades generated answers.

## Who labels: provenance and audit

Each row records who filled it in `labelled_by`: a person's handle, or `claude` for model
labels. The first pass was model-labelled. Five labelling agents worked from the corpus
itself, not only the candidate pool, so a label isn't limited to what the retrievers find.
Model labels are *silver* labels, and they're reported that way:

- a reviewer checks a seeded random sample, and the agreement rate (with a 95% CI) is
  published next to every result on this set;
- results can be broken down by `labelled_by`;
- a human label always wins: `apply-labels` never overwrites a row that already carries
  different labels.

```bash
uv run vllm-rag eval audit-sample --n 30     # -> data/eval/audit_sheet.csv (seeded sample)
# reviewer fills agree_answerable_y_n, agree_sources_y_partial_n, agree_answer_y_n (+ comment)
uv run vllm-rag eval audit-score             # agreement + CI -> data/eval/audit_result.json
```

## Workflow

```bash
# label rows in data/eval/label_sheet.csv (spreadsheet, keep CSV UTF-8), or merge a label file:
uv run vllm-rag eval apply-labels reference/labels.csv
uv run vllm-rag eval import-labels           # validates; writes data/eval/labelled.jsonl
uv run vllm-rag eval run --name v2_labelled  # the labelled set appears in every run
uv run vllm-rag eval export-labels           # labels only -> reference/labels.csv (commit this)
```

**Where labels live.** The sheet lives under gitignored `data/` and contains users' issue
text. The committed artifact is `reference/labels.csv`: ids and labels only, with `c<N>`
refs resolved to real source tokens. `scripts/reproduce.sh` merges it back into a
freshly built sheet.

`import-labels` lists every row that doesn't parse, with the reason. Blank rows are
skipped, so a partial set works. Re-running `eval build-sets` never overwrites a sheet
with labels or candidates; it writes `label_sheet.new.csv` instead.

## Columns

Read the `title`, `question` and `accepted_answer` (open `url` if you need the full
thread), then fill:

| column | what to write |
|---|---|
| `answerable_y_n` | **y** if the snapshot corpus (vLLM docs at the pinned tags, release notes, other resolved issues) contains what's needed to answer. **n** if it doesn't: the fix was never documented, the answer is only in a PR diff, it's a one-off environment problem, or the thread never resolved it. |
| `gold_sources` | For **y** rows, every source a good answer would cite, separated by `;`. Leave blank for **n** rows. |
| `gold_answer` | One or two sentences: the answer a helpful maintainer would give, e.g. "Upgrade to ≥0.9.1 (fixed by #19093), or pass `--dtype float16`." Optional for **n** rows. |
| `applies_to_versions` | The versions the answer holds for: `0.9.1`, `>=0.9.1`, `<0.10.0` or `all`, comma-separated. Leave blank if version doesn't matter. |
| `notes` | Anything odd, e.g. "two valid answers" or "question is really a feature request". |

## `gold_sources` tokens

The `candidates` column lists possible sources found by BM25 and dense retrieval, plus the
sources the thread itself links (marked `[linked]`). Candidates are grouped by type and then
sorted alphabetically, **not** by retrieval rank, so the order says nothing about relevance.

| token | meaning |
|---|---|
| `c3` | candidate 3 of this row |
| `docs/serving/lora.md` | a docs page (any version) |
| `issue:12345`, `discussion:678`, `release:v0.10.1` | a corpus record |
| `https://github.com/vllm-project/vllm/issues/12345` | same as `issue:12345`; discussions and `releases/tag/…` URLs work too |
| `https://docs.vllm.ai/en/latest/serving/lora.html` | resolved to the docs page |

You may cite sources that aren't among the candidates; that's what keeps the eval from
only rewarding what the current retrievers already find. PR links aren't accepted because
PRs aren't in the corpus; cite the release that shipped the PR instead.

## Judgement calls

- **What counts as a gold source?** One a user could act on: it states the fix, the
  setting, or the limitation. A thread that merely reports the same error isn't gold
  unless it contains the resolution.
- **Fixed-in-release questions:** the release (`[linked]`) is gold. A user on an older
  version needs "upgrade to vX". Set `applies_to_versions` to `<vX` for the bug, or leave
  it blank.
- **Several valid sources:** list them all. Retrieval scores a hit on any of them.
- **Unsure:** answer `n` and explain in `notes`. A smaller, confident test set beats a
  bigger, noisy one.
