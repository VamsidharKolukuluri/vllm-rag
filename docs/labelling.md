# Hand-labelling guide

`data/eval/label_sheet.csv` holds 250 real questions: GitHub issues and discussions created
after the eval cutoff (2025-06-01), sampled across strata of topic × answer confidence ×
"names a version". Once labelled, they become the held-out **test set**. Its job is to settle
the decisions the synthetic sets can't (see `docs/experiments.md`, EXP-2 and EXP-5), and in
Phase 3 to grade generated answers.

Budget: about 20–30 s per clear row and 1–2 min for hard ones, so roughly 1.5–2 hours in
total. You can stop anywhere: blank rows are skipped on import, so a partial set already
works.

## Workflow

```bash
# 1. open data/eval/label_sheet.csv in a spreadsheet (keep it CSV, UTF-8)
# 2. fill the five label columns for as many rows as you like
uv run vllm-rag eval import-labels          # validates; writes data/eval/hand_labelled.jsonl
uv run vllm-rag eval run --name v2_hand     # hand_labelled now appears in every run
```

`import-labels` lists every row that doesn't parse, with the reason. Fix those rows and run
it again. Re-running `eval build-sets` never overwrites a sheet that has labels; it writes
`label_sheet.new.csv` instead.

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
