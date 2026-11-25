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

### Label audit: model audit done, human audit not done

The human audit (above) needs a reviewer who knows vLLM; it hasn't been done. In its place
there is a **model audit** (`eval audit-llm`, `src/vllm_rag/evals/audit_llm.py`).
`claude-sonnet-5-5`, effort medium, checks the same seeded 30-row sample, using this guide
as its rubric. The labels came from Claude labelling agents, so the two can share blind
spots. Read the result as a consistency check, not a human audit.

| aspect | agreement [95% CI] | n |
|---|---|---|
| answerable call | 0.93 [0.83, 1.00] | 30 |
| cited sources contain the answer (rows labelled answerable) | 0.89 [0.71, 1.00] | 14 |
| gold answer is faithful (rows labelled answerable; the only ones scored) | 0.93 [0.79, 1.00] | 14 |
| gold answer is faithful (all rows, incl. unscored notes on unanswerable rows) | 0.77 [0.60, 0.90] | 30 |

**The first run of the auditor was discarded, with its outputs kept** (`data/eval/audit_llm_v1.*`).
It showed 0.60 / 0.54 agreement, but its comments proved two instrument bugs, not label errors:
- **The prompt asked "ANSWERABLE: y/n"**, and the model often wrote its own answerability
  call instead of whether it agreed (e.g. "Agree that the issue is not answerable", recorded
  as "n").
- **The auditor didn't see the issue's fixed-in release and closing PRs**, which the
  labellers used. So it called PR-based gold answers "unsupported".

The fields were renamed to `AGREE_*` and the resolution metadata was added. Nothing else
changed. The 0.93 rates are from that second run.

**Labels flagged for a human decision (not changed):**
- `issue:24620`: labelled answerable, but it's a multi-step refactor tracker. The cited PR
  is only its first step.
- `issue:63811`: labelled unanswerable ("not released"), but its fix PR #63827 shipped in
  0.33.0, so the release notes may document it.
- `issue:21099`: labelled unanswerable. The auditor thinks the engine-args docs cover
  `max_model_len`.

Several unanswerable rows carry gold-answer notes the auditor found unsupported. They aren't
used in any metric (the judge scores answerable items only).

### Full model audit (all 250 labels)

`uv run vllm-rag eval audit-llm --full` runs the same auditor over every model-made label
(`reference/audit_llm_full_result.json`):

| aspect | agreement [95% CI] | n |
|---|---|---|
| answerable call | 0.97 [0.95, 0.99] | 247 |
| cited sources contain the answer | 0.91 [0.87, 0.95] | 131 |
| gold answer is faithful, on answerable rows | 0.90 [0.85, 0.95] | 131 |

Three replies used a value outside the format ("partial" for the answer) and are unscored.
The auditor flagged 18 labels. I checked each against the corpus and wrote a proposal
(`reference/label_fix_proposals.json`):
- **Make unanswerable (5):** #22126, #24620, #56797, #25502, #34993. Tentative or unconfirmed
  maintainer replies, trackers, or fixes that live only in a comment.
- **Rewrite the gold answer (9):** drop claims that neither the thread nor the sources make,
  or fix a misattribution.
- **Keep (4): the auditor was wrong.** On #26639 and #31679, the fix PRs aren't in the
  release notes, so "unanswerable" stands. On #22308, the docs page does list the flag; the
  auditor's excerpt cut it. On #21099, the auditor guessed with no evidence.

**Sensitivity: the conclusions don't depend on these labels.** `bash scripts/label_sensitivity.sh`
applies all 14 proposed fixes in a scratch copy and re-scores the headline runs (official
labels untouched; 18 new judge calls, replayable from `reference/llm_responses_sensitivity.jsonl.gz`):

| run | gold in context | judge score | abstention correct |
|---|---|---|---|
| ANS-3, Qwen3-4B | 0.522 → 0.519 | 0.265 → 0.267 | 0.536 → 0.524 |
| ANS-6, Opus | 0.522 → 0.519 | 0.373 → 0.384 | 0.648 → 0.652 |
| ANS-8, Opus + selection | 0.634 → 0.628 | 0.489 → 0.504 | 0.700 → 0.696 |

Every number moves by at most 0.015, and the decisive comparisons keep CIs that exclude 0
under the revised labels:
- ANS-8 vs ANS-6: gold in context +0.108 [+0.05, +0.17], judge +0.120 [+0.07, +0.17];
- Opus vs the 4B model: judge +0.116 [+0.06, +0.18].

**Blind adjudication by a third model.** No vLLM-literate reviewer was available, so
`uv run vllm-rag eval adjudicate-fixes` gives each of the 14 proposals to `claude-opus-5-5`
(effort high). It sees the issue, the maintainers' reply, the resolution metadata, excerpts of
every source either side cites, and the current and proposed labellings as "A" and "B" in a
seeded random order. It isn't told which one is the proposal or why it was made, so it can't
defer to it. A fix counts as approved only if Opus picks the proposed side; UNSURE keeps the
current label. Result (`reference/label_fix_adjudication_result.json`, replayed by
`scripts/reproduce.sh`; 19 calls with the re-run below, $0.41):

| proposals | Opus picked the fix | Opus kept the current label |
|---|---|---|
| make unanswerable (5) | 1: #25502 | 4: #22126, #24620, #56797, #34993 |
| rewrite the gold answer (9) | 7 | 2: #34545, #20806 |

It mostly rejected the flips to unanswerable. In each case it pointed to a corpus source
that does name the fix: v0.11.1 lists #25103, the PR that closed #24620; v0.31.0 lists
#57432, the fix the maintainer named for #56797; #34969 records the revert behind #34993's
CI failure. These are judgement calls (a tracker closed by its first step, a fix the
maintainer only expected to work), and the adjudicator's reading is as defensible as the
proposal's, so they stay answerable. On #34545 and #20806 the current answers keep facts
the proposal dropped (the version mismatch, the source the maintainer closed the issue with).

The first adjudication run had an instrument bug. A proposed "unanswerable" labelling still
showed the old gold answer, which isn't scored on unanswerable rows, and Opus called that
self-contradictory once (#56797). The fix shows "not used for unanswerable items" there.
The re-run (only the 5 flip prompts changed) gave the same 14 decisions.

**Status: applied and reviewed.** I checked all 14 adjudications on the grading desk
and accepted them unchanged on 2026-11-17. The 8 accepted fixes were applied with
`uv run vllm-rag eval revise-labels reference/label_fix_decisions.json --reviewer ...`, and
`scripts/rescore_after_relabel.sh` re-scored every run (36 new judge verdicts for the edited gold
answers, some replayed from the sensitivity check's cache; $0.09). The original labels are in `reference/labels_before_fixes.csv`, which the
adjudication replay uses as its current side. The sensitivity table above was computed on the
original labels; the script now compares the revised labels with all 14 fixes applied.

## The fresh set (ANS-10b)

A second set of 250 questions (`data/eval_fresh/`, `uv run vllm-rag eval build-fresh-sheet`)
was drawn on 2026-11-15 from eval candidates not in the first set, with the same stratified
sampler (seed 20261115). Five Claude labelling agents labelled it with this guide before any
answer ran (`reference/labels_fresh.csv`, 112 answerable). Mid-run, one agent turned out to
cite releases whose notes don't name the fix; all five were given the first set's rule (a
release is gold only if its notes list the fix) and re-checked every row. The model audit
above, run on all 250 rows, agrees with 0.94 of the answerable calls, 0.90 of the gold sources
and 0.91 of the scored gold answers (`reference/audit_llm_fresh_result.json`). None of its
flags were acted on: the set was used once, for ANS-10b, and that result holds without the
flagged rows (docs/experiments.md).

## Workflow

```bash
# label rows in data/eval/label_sheet.csv (spreadsheet, keep CSV UTF-8), or merge a label file:
uv run vllm-rag eval apply-labels reference/labels.csv
uv run vllm-rag eval import-labels           # validates; writes data/eval/labelled.jsonl
uv run vllm-rag eval run --name v2_labelled  # the labelled set appears in every run
uv run vllm-rag eval export-labels           # labels only -> reference/labels.csv (commit this)
```

**Where labels live.** The sheet lives under gitignored `data/` and contains users' issue
text. The committed artifact is `reference/labels.csv`: ids, labels and the stratum each row was
sampled in, with `c<N>` refs resolved to real source tokens. `scripts/reproduce.sh` rebuilds the sheet rows for
exactly those ids from `eval_candidates.jsonl` (`eval sheet-from-labels`; re-sampling with
`build-sets` can pick other questions when the candidate pool changes) and merges the labels
back in. The fresh set is rebuilt the same way from `reference/labels_fresh.csv`.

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
