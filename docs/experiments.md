# Retrieval experiment log

Every change to retrieval is one experiment: a hypothesis, a single changed variable
(a config diff in `config/experiments/`), a paired comparison on the same eval items, and a
decision. Results are reproducible with:

```bash
uv run vllm-rag index build --config config/experiments/<exp>.yaml
uv run vllm-rag eval run --name <exp> --config config/experiments/<exp>.yaml
uv run vllm-rag eval compare <baseline-run> <exp>
```

**How to read the numbers**
- **MRR@10** is record-level: chunks collapse to their source record.
- **Brackets** are 95% bootstrap confidence intervals.
- **Δ** is a *paired* bootstrap (same items, candidate − baseline). It counts as
  significant when the CI excludes 0.

**Eval sets** (see `src/vllm_rag/evals/datasets.py` for how each is derived and its biases)

| set | n | kind | gold |
|---|---|---|---|
| `docs_link` | 179 | real user questions (issue/discussion bodies) | the docs page a maintainer linked in the answer |
| `engine_args_version` | 57 | synthetic, templated | the engine-args page *for the version asked about* |
| `release_lookup` | 150 | synthetic, templated | the release whose notes contain the change |
| `labelled` | 134 (+116 unanswerable) | real post-cutoff questions, model-labelled, model-audited (human audit pending) | every corpus source a good answer would cite (docs, threads, release notes) |

**Caveat on selection bias.** EXP-0 to EXP-3 were decided on the same items they're
reported on. Each tested one hypothesis stated in advance rather than sweeping parameters,
which limits the optimism. EXP-5 introduced a dev/test split for tuning. EXP-6 adds
`labelled`, a held-out set of real questions that no earlier decision touched.

---

## EXP-0: baseline (`v0_baseline`)

Setup:
- **Chunks:** 78,385, sized with the embedding model's own tokenizer, at most 480 tokens.
- **Retrievers:** BM25 (bm25s + Snowball), dense (`bge-small-en-v1.5`, exact search) and
  hybrid (reciprocal rank fusion, RRF).
- **Variants:**
  - `mixed`: one top-k over all sources
  - `per_source`: a ranked list per source type
  - `per_source+version`: also filters docs to a version the query names

Two findings shaped everything that followed:

1. **Source imbalance.** In a mixed index, 91% of top-10 results for real questions are other
   GitHub issues (issues are 87% of chunks). The linked docs page almost never surfaces
   (hybrid MRR 0.018). Per-source retrieval lifts it to 0.226 (paired Δ +0.21
   [+0.16, +0.26]). That's the strongest single effect measured, and it's a product design
   choice: show "Docs" and "Related issues" as separate result lists.
2. **Version confusion.** Asked for a default "in vLLM 0.29.0", BM25 returns the engine-args
   page for the *wrong* release at rank 1 40% of the time. Filtering docs to the version the
   query names raises BM25 MRR from 0.47 to 0.74. The version comes from the query text via
   the Phase 1 detector, never from the gold label.

   A bug found and fixed along the way: queries naming a version *outside* the pinned docs
   (e.g. a user on 0.8.1) were filtered to zero docs. The filter now applies only when the docs
   cover the version.

Also caught here:
- a 2× chunk-length error (character budgets overflowed bge's 512-token limit for about 50%
  of chunks)
- a faiss/torch OpenMP segfault on macOS; dense search is now exact numpy

## EXP-1: finer release-note chunks, adopted (`release_notes_fine`, then `v1`)

**Hypothesis.** Dense retrieval misses release-note changes because each 480-token chunk is a
list of about 20 PR one-liners, so one change is a small fraction of the embedding.

**Change.** Release notes chunked at 128 tokens; everything else identical. With the
embedding cache, only 4,545 chunks were re-embedded.

| release_lookup MRR@10 | v0 | EXP-1 | paired Δ |
|---|---|---|---|
| dense, per_source | 0.135 | 0.430 | **+0.295** [+0.22, +0.38] |
| hybrid, per_source | 0.313 | 0.706 | **+0.393** [+0.31, +0.48] |
| hybrid, mixed | 0.235 | 0.556 | **+0.321** [+0.25, +0.40] |

No significant change on `docs_link` or `engine_args_version`; every CI includes 0.
**Adopted** into `config/rag.yaml` (`max_tokens_by_source.release_notes: 128`).

## EXP-3: query cleaning, adopted (`query_clean`, then `v2`)

**Hypothesis.** Real questions are raw issue bodies (template headings, the collect_env line,
pasted code and logs), and the noise dilutes both lexical and dense queries.

**Change.** `retrieval.query_mode: clean` keeps the title plus question prose, and drops fenced
code, the env summary and template headings. Also tried: `title` only.

| docs_link MRR@10, paired Δ vs v1 | clean | title |
|---|---|---|
| bm25, per_source | **+0.038** [+0.01, +0.07] | +0.023 [−0.03, +0.08] |
| dense, per_source | **+0.047** [+0.01, +0.08] | +0.015 [−0.03, +0.07] |
| hybrid, per_source | +0.012 [−0.02, +0.05] | +0.018 [−0.03, +0.07] |

A small but significant gain for the individual retrievers; hybrid isn't significant.
Single-line synthetic queries are unaffected by construction (Δ exactly 0).
**Adopted** (`clean`). `title` was rejected: no significant gain, and it throws away the error
text users paste.

## EXP-2: larger embedding model, not adopted as default (`bge_base`)

**Hypothesis.** Dense recall is limited by model capacity (`bge-small`, 33M parameters).

**Change.** `bge-base-en-v1.5` (110M, pinned). It uses the same WordPiece tokenizer, so the
chunks are identical and only the embedder changes.

| paired Δ MRR@10 vs v2 | dense | hybrid |
|---|---|---|
| docs_link, per_source | +0.021 [−0.03, +0.07] | **+0.053** [+0.02, +0.09] |
| engine_args_version, per_source | +0.044 [−0.03, +0.13] | +0.024 [−0.04, +0.09] |
| release_lookup, per_source | −0.031 [−0.09, +0.02] | −0.009 [−0.06, +0.04] |

**Cost:** 14,711 s to embed 81,810 chunks on an M3 Pro (MPS), versus 740 s for bge-small:
about 20× slower in practice (3× from parameters, the rest from MPS throughput on long
sequences), and a 2× larger index.

**Not adopted as the default.** There's a significant gain on real questions for hybrid only
(dense alone isn't significant), and nothing elsewhere. A four-hour build on a laptop breaks
the "clone, run one command, reproduce" goal for a modest, single-retriever gain. It stays a
ready-to-run option (`config/experiments/bge_base.yaml`) for CUDA machines, and it should be
re-tested against the labelled real set.

## EXP-4: cross-encoder reranking, rejected (`rerank`)

**Hypothesis.** A cross-encoder (`bge-reranker-base`, 278M parameters, pinned) reads query and
chunk together, so it should rank the right passage higher than independent embeddings do,
especially for long real questions.

**Change.** Re-score the top 30 hybrid candidates; reported as an extra retriever,
`hybrid+rerank`. Paired MRR@10 deltas within the same run:

| set, variant | rerank − hybrid | rerank − bm25 |
|---|---|---|
| docs_link, per_source | −0.003 [−0.05, +0.04] | +0.029 [−0.02, +0.08] |
| engine_args_version, per_source+version | **−0.270** [−0.37, −0.17] | **−0.321** [−0.42, −0.23] |
| release_lookup, per_source | **+0.256** [+0.19, +0.32] | **−0.031** [−0.06, −0.01] |

**Rejected.** On real questions there's no measurable gain. On release lookups it only repairs
the damage the weak dense side does to hybrid, and still loses to plain BM25. On version
questions it's significantly worse: given "default of `--X` in vLLM 0.29.0", it prefers prose
pages that *mention* the flag over the terse engine-args entry that *states* the default. Not
worth a 278M model and ~10 extra minutes per eval run. Worth revisiting with an LLM-based
reranker in Phase 3, or with in-domain fine-tuning.

## EXP-5: weighted fusion, tuned on dev and tested on test; not adopted (`fusion_*`)

**Hypothesis.** Equal-weight RRF lets the weaker retriever drag hybrid below its best
component. A tuned weight should fix that.

**Method.** This is the first *tuned* change, so the sets get a deterministic 50/50 dev/test
split (by hash of item id, `--split dev|test`). On dev, sweep the dense weight over
{0.25, 0.5, 1, 2, 4} with BM25 fixed at 1. The objective, fixed in advance, is hybrid MRR@10
in the deployed variant (`per_source+version`), macro-averaged over the three sets.

| dense weight (dev) | 0.25 | 0.5 | 1 | 2 | 4 |
|---|---|---|---|---|---|
| macro MRR@10 | **0.639** | 0.629 | 0.585 | 0.534 | 0.505 |
| docs_link | 0.239 | 0.256 | 0.228 | 0.223 | 0.224 |

Held-out **test**, weight 0.25 vs 1, paired:
- macro Δ **+0.071** [+0.04, +0.11]
- release_lookup **+0.138** [+0.09, +0.19]
- engine_args_version **+0.106** [+0.04, +0.18]
- docs_link −0.030 [−0.07, +0.01]

**Not adopted, despite the significant macro gain.** The gain comes entirely from the two
synthetic sets, which are lexical by construction (templated questions that name the exact
flag or PR title). On real user questions the change trends *negative*. Adopting it would
optimize toward my own templates. Deferred until the labelled real-question set can
arbitrate. The principled follow-up is query-type routing (short keyword lookups →
BM25-heavy; long natural-language questions → equal weights), validated on real questions.

---

## EXP-6: the labelled real-question set, and what it settled (`v2_labelled`, `v3`)

**The set.** 250 post-cutoff questions, stratified by topic × answer confidence × whether a
version is named, labelled per `docs/labelling.md`. Results: 134 answerable, with 177 gold
sources, and 116 not answerable from the corpus. Many of the 116 were fixed in v0.33.0,
after the snapshot; the rest are fixes found only in PR diffs, unresolved threads, or
out-of-tree causes. The unanswerable rows are kept for Phase 3 abstention evals.

How the labels were made, and the caveats that follow:
- **Who labelled.** Five labelling agents wrote the labels (`labelled_by = claude`).
  These are silver labels, and a human audit of 30 seeded rows is pending
  (`eval audit-sample`, `eval audit-score`). *Update (Phase 3): a second-model audit of all
  250 labels, with a sensitivity check, is in [labelling.md](labelling.md).*
- **Independent of the retrievers.** The agents searched the corpus text directly, so
  39 of the 177 gold sources (22%) lie outside the BM25 + dense candidate pool. For 24
  questions, *none* of the gold sources was in the pool.
- **Pooling bias.** The pool came from bge-small. That slightly favours v2 over bge-base
  in the comparison below, so treat a bge-base deficit with that in mind; a bge-base gain
  is unaffected.
- **Consistency.** 26 developer-facing rows (CI failures, refactors, trackers) are tagged
  `[dev]` in notes. Where a release note lists the fixing PR, they count as answerable. One
  row that broke this rule (issue:27078) was reconciled.

**Scoring without peeking at the gold.** Gold types are mixed, and choosing the result list
from the gold would leak the label. So `per_source` on this set searches all three lists
(docs, threads, release notes) and scores the best rank in any of them. (My first version
picked the lists from the gold; I caught and fixed that before reporting anything.)

| MRR@10 (per_source+version) | bm25 | dense | hybrid | routed |
|---|---|---|---|---|
| labelled, all 134 | 0.491 [0.41–0.57] | 0.442 [0.37–0.52] | 0.472 [0.40–0.55] | **0.527** |
| gold is a docs page (25) | 0.365 | **0.511** | 0.406 | — |
| gold is a release note (75) | **0.481** | 0.331 | 0.390 | — |

For comparison, a single mixed top-10 scores 0.18–0.20. Per-source lists are worth
+0.27–0.31, all significant: the EXP-0 finding holds on real questions.

**The re-tests it settles**

| question | paired Δ MRR@10 on `labelled` | decision |
|---|---|---|
| EXP-2: bge-base instead of bge-small | dense −0.029 [−0.08, +0.03]; hybrid +0.027 [−0.01, +0.07] | **closed: keep bge-small.** No gain on real questions. The docs_link-only hybrid gain (+0.053) doesn't generalise. |
| EXP-5: dense weight 0.25 in RRF | hybrid +0.007 [−0.03, +0.04] | **closed: keep equal weights.** The gain is confined to the templated sets, as suspected. |

**Routing by list (`routed`).** The table above shows dense winning on docs-page gold and
BM25 on release-note gold, the same split as docs_link vs release_lookup. So `routed`
uses a fixed retriever per list: dense for docs, BM25 for release notes, hybrid for
threads. Disclosure: the mapping came from the derived sets' winners, but I saw the
labelled-set breakdown before running it.

| paired Δ MRR@10, routed minus … | bm25 | hybrid |
|---|---|---|
| labelled | +0.036 [−0.02, +0.09] | +0.055 [−0.00, +0.12] |
| engine_args_version | **−0.250** [−0.35, −0.15] | **−0.200** [−0.27, −0.13] |

**Not adopted.** It has the best point estimate on real questions, but nothing significant,
and it's clearly worse on flag lookups. Those target docs but are lexical: "default of
`--max-num-seqs`" needs exact term matching. Routing by *query type* rather than by list
remains the open idea. It needs more labelled data to decide honestly.

## Data fix: missing 0.8.x releases in the commit→release index (`v3`)

**How it was found.** A labelling agent noticed a `fixed_in` that disagreed with the release
notes. Measured across the corpus, 277 of 3,053 issue-linked PRs had release notes that
named an *earlier* release than `fixed_in`.

**Cause.** vLLM has branches named `v0.8.0` … `v0.8.5` alongside the tags. In that case
`git for-each-ref --format=%(refname:short)` prints the tags as `tags/v0.8.0`. They then
failed the release-name check and dropped out of the release index. Their commits mapped to
0.8.5.post1, and the version detector didn't know them either: "vLLM 0.8.4" in an issue
resolved to nothing.

**Fix.**
- Tag names come from `refname:lstrip=2`.
- Every git call addresses tags as `refs/tags/…`, so a same-named branch can't shadow one.
- A regression test reproduces the branch/tag clash.

**Effect.**
- **Release index:** 100 releases (was 94).
- **Linked PRs:** 235 PRs corrected, all 0.8.5.post1 → 0.8.0–0.8.5.
- **Version detection:** 269 issues gained a detected version.
- **Disagreements with release notes:** 277 → 40. The residue was patch-release
  cherry-picks, fixed in v4 (next section).
- **Retrieval metrics:** unchanged. The eval items are identical (checked with
  `items_sha256`, a hash over id/query/gold/exclude), and every v3 − v2 delta is 0 within
  its CI. It's a correctness fix to version facts, which Phase 3 answers will state.

## Data fix: patch-release cherry-picks (`v4`)

**Problem.** `fixed_in` was the first release whose history contains the PR's merge commit.
A fix that is cherry-picked onto a patch-release branch is a *different* commit, so a PR
shipped in v0.15.1 showed up as fixed in v0.16.0. Of 1,854 issue-linked PRs that both git
and the release notes place, 34 disagreed, and in 33 of them the notes named the earlier
release.

**Checked first.** For each sampled disagreement, `git log refs/tags/<patch> --grep "(#N)"`
finds a commit with the same squash-merge subject inside the patch release. The notes were
right and the index was missing the cherry-pick.

**Fix (git stays the single source of truth).** The release index also maps PR number to
first release, read from commit subjects ending in `(#N)`. `fixed_in` is the earlier of that
and the merge-commit release. A regression test builds a repo with a cherry-picked fix.
Release notes are kept as an independent cross-check, not an input, so issue ingestion
doesn't depend on another output.

**Effect.**
- **Corrections:** 60 of 2,902 linked PRs corrected (58 to an earlier patch release, 2
  newly placed), across 66 issues. No other field changed.
- **Disagreements with release notes:** 34 → 12.
  - In 11 of them, git has the cherry-pick in an earlier patch release whose notes don't list
    it (checked by hand), so git is right.
  - The one left (#38083) shipped in v0.18.1 inside commits titled "merge" or "cherry-pick
    …" that carry no PR number. Only the notes know.
- **Retrieval:** no significant change. The labelled set is identical. A few
  `engine_args_version` items moved by one rank under BM25, because the changed release
  strings shift term statistics. The largest Δ MRR@10 is −0.008 [−0.05, +0.04]. v4 is the new
  reference (`reference/v4_summary.json`).

---

## Current state (v4) and open questions

| set | best retriever (v4) | MRR@10 |
|---|---|---|
| labelled (real, held-out) | bm25, per_source+version | 0.491 (routed 0.527, n.s.) |
| docs_link | dense, per_source | 0.248 |
| engine_args_version | bm25, per_source+version | 0.768 |
| release_lookup | bm25, per_source | 0.992 |

- **Settled.** Per-source lists and the docs version filter matter. bge-base, the
  reranker, weighted fusion and routing by list don't move real questions significantly.
- **Default for Phase 3.** BM25 per-source with the version filter is simplest and never
  significantly worse. For an LLM reading the top 10 of each list, recall@10 matters more
  than MRR: on `labelled` that's 0.72 (bm25) and 0.70 (hybrid).
- **Open.** The human audit of the model labels; routing by query type.

---

# Phase 3: answer experiments

> **Labels revised on 2026-11-14.** Every experiment below was decided, and its numbers are
> reported, on the original labels (134 answerable, 116 not). Afterwards 8 label fixes, accepted
> by a blind model adjudication, were applied (docs/labelling.md), leaving 133 answerable and 117
> not. Every answer metric moved by at most 0.006, and every decision holds. On the revised labels:
> ANS-8 vs the ANS-8b control +0.113 [+0.06, +0.17] gold in context and +0.113 [+0.06, +0.17]
> judge; Opus vs the 4B model judge +0.113 [+0.06, +0.18]; ANS-10 vs ANS-8 judge
> +0.045 [-0.00, +0.09], still not adopted. The current numbers are in the README and `reference/`.

Every answer experiment runs on all 250 labelled questions: 134 answerable and 116 that the
corpus can't answer. A question's own thread is always excluded from its sources. Metrics
are deterministic and need no judge (`src/vllm_rag/evals/answers.py`):

| metric | on | what it checks |
|---|---|---|
| abstention correct | all 250 | declined exactly when the question is unanswerable |
| abstained (recall) | 116 unanswerable | the model says it can't answer |
| false abstain | 134 answerable | the model declines an answerable question |
| citations valid | answered | at least one citation, and every cited number exists |
| gold in context | answerable | a gold source was among the sources given (retrieval ceiling) |
| cited gold | answerable | the answer cites a gold source; also reported when gold was in context |
| version hit | answerable whose gold answer names a 0.x version | the answer names that version |
| unsupported version | answered | the answer names a vLLM version found in neither the question nor any source |

Runs and comparisons:

```bash
uv run vllm-rag eval answers --name <run> [--config config/experiments/answer_<x>.yaml]
uv run vllm-rag eval compare-answers ans_base <run>
uv run vllm-rag eval answers --name <run> --offline-llm   # re-score from data/llm_cache, no model
```

The model is local: Qwen3-4B-Instruct-2507, 4-bit MLX, pinned revision, greedy decoding,
about 11 s per answer on an M3 Pro. Every call is cached by model identity and prompt hash,
so a rerun is byte-identical and free. No API key was available when ANS-1 to ANS-5 ran;
the Claude runs (ANS-6 onwards) and the judge came later. The same experiments on Claude are
a config switch (`config/experiments/answer_claude.yaml`).

## ANS-1: baseline (`ans_base`)

**Setup**
- **Retrieval:** v4 default, BM25 per-source lists with the docs version filter. The answer
  layer's lists were checked to be identical to the eval runner's on all 134 answerable
  items.
- **Sources:** 3 docs, 3 threads and 2 release notes, best chunk each.
- **Prompt:** the `versioned` prompt: user version, source versions, fix releases and an
  upgrade rule.

| metric | mean [95% CI] | n |
|---|---|---|
| abstention correct (all) | 0.552 [0.49–0.61] | 250 |
| abstained, on unanswerable (recall) | 0.224 [0.16–0.30] | 116 |
| abstained, on answerable (false abstain) | 0.164 [0.10–0.23] | 134 |
| citations valid, on answered | 0.931 [0.90–0.97] | 202 |
| gold source in context, on answerable | 0.485 [0.40–0.57] | 134 |
| cited a gold source, on answerable | 0.306 [0.23–0.39] | 134 |
| cited a gold source, when gold in context | 0.631 [0.51–0.75] | 65 |
| names the gold version, when gold names one | 0.381 [0.30–0.48] | 105 |
| names an unsupported version, on answered | 0.020 [0.01–0.04] | 202 |

**Reading it.**
- **Abstention is the weak point.** The model declines only 22% of unanswerable questions.
  Its abstention precision is 0.54, about the base rate. On 90 of the 116, it wrote a
  confident answer from sources that were related but not on point: a similar error, the
  feature's general docs, or another model.
- **Retrieval caps the answer.** A gold source is among the 8 given sources for only 49%
  of answerable questions. Given one, the model cites it 63% of the time.
- **Version misses are mostly retrieval.** Of 65 misses on questions whose gold answer
  names a version, in 39 that version appears in no source given to the model. In 26 the
  version was there and the answer omitted it.
- **Invented versions are rare.** 2% of answers name an unsupported version. The model
  mostly fails by answering a nearby question, not by making up facts that are easy to
  check.

## ANS-2: version information in the prompt (`ans_naive` vs `ans_base`)

**Hypothesis.** Giving the model the user's version, each source's versions and each fix's
release, plus an upgrade rule, makes answers name the right release more often.

**Change.** The `naive` prompt: the same sources, numbering, citation rule and abstention
rule, but no version line, no version/fix metadata on sources and no upgrade rule
(`config/experiments/answer_naive.yaml`).

| metric (candidate − baseline, paired) | n | Δ [95% CI] |
|---|---|---|
| abstention correct (all) | 250 | −0.056 [−0.13, +0.02] |
| abstained, on unanswerable | 116 | **+0.293** [+0.20, +0.39] |
| abstained, on answerable (false abstain) | 134 | **+0.358** [+0.26, +0.45] |
| cited a gold source, on answerable | 134 | **−0.127** [−0.22, −0.04] |
| cited a gold source, when gold in context | 65 | **−0.262** [−0.43, −0.09] |
| names the gold version, when gold names one | 105 | **−0.200** [−0.30, −0.10] |
| names an unsupported version, on answered | 112 | −0.027 [−0.06, +0.00] |

**Result.** Without version information the model declines about half of *all* questions:
52% of unanswerable and 52% of answerable. Its abstention accuracy doesn't change
(n.s.), so it hedges more without being any more selective. On the questions it does
answer it cites gold less often, and it names the right version less than half as often
(0.18 vs 0.38).

**Decision: keep `versioned`.** Metadata on sources helps the model use them. This is also
why abstention recall is never reported alone: here it rose by 0.29 while the system got
no better at telling answerable from unanswerable.

## ANS-3: one version per docs page (`ans_dedupe` vs `ans_base`)

**Hypothesis.** Each docs version is its own record, so when the question names no version
that the docs cover, one page can take all three docs slots (e.g. the same page for
0.29.0, 0.30.0 and 0.31.0). That happened on 226 of the 250 baseline questions. Keeping
only the best-ranked version of each page gives the model more distinct evidence.

**Change.** `answer.dedupe_docs_pages: true` (`config/experiments/answer_dedupe.yaml`).
Threads and release notes are unaffected.

| metric (candidate − baseline, paired) | n | Δ [95% CI] |
|---|---|---|
| abstention correct (all) | 250 | −0.016 [−0.06, +0.03] |
| abstained, on unanswerable | 116 | −0.017 [−0.07, +0.03] |
| abstained, on answerable (false abstain) | 134 | +0.015 [−0.05, +0.08] |
| citations valid, on answered | 186 | +0.011 [−0.04, +0.05] |
| gold source in context, on answerable | 134 | **+0.037** [+0.01, +0.07] |
| cited a gold source, on answerable | 134 | −0.022 [−0.08, +0.04] |
| cited a gold source, when gold in context | 65 | −0.046 [−0.17, +0.08] |
| names the gold version, when gold names one | 105 | +0.029 [−0.03, +0.10] |
| names an unsupported version, on answered | 186 | +0.000 [−0.02, +0.02] |

**Result.** The retrieval ceiling rises by 3.7 points (significant): five more answerable
questions get a gold page into context. Nothing the model writes changes measurably.

**Decision: adopt (now the default in `config/rag.yaml`).** The change removes a defect,
costs nothing and makes the context strictly more varied, and the higher retrieval ceiling
matters more for a stronger model than this 4B one. It isn't credited with any answer
gain. Earlier runs are pinned to the old behaviour (`config/experiments/answer_base.yaml`,
`answer_naive.yaml`, `answer_strict.yaml`) so they replay exactly.

## ANS-4: more sources (`ans_wide` vs `ans_base`)

**Hypothesis.** Retrieval caps the answer (ANS-1: gold in context for 49%). Giving the model
13 sources instead of 8 (5 docs, 5 threads, 3 release notes; docs deduplicated as in ANS-3)
raises that ceiling, and the model cites gold more often.

**Change.** `config/experiments/answer_wide.yaml`.

| metric (candidate − baseline, paired) | n | Δ [95% CI] |
|---|---|---|
| abstention correct (all) | 250 | +0.028 [−0.02, +0.08] |
| abstained, on unanswerable | 116 | +0.035 [−0.05, +0.11] |
| abstained, on answerable (false abstain) | 134 | −0.022 [−0.08, +0.04] |
| citations valid, on answered | 181 | −0.028 [−0.08, +0.03] |
| gold source in context, on answerable | 134 | **+0.082** [+0.04, +0.13] |
| cited a gold source, on answerable | 134 | −0.045 [−0.13, +0.03] |
| cited a gold source, when gold in context | 65 | **−0.154** [−0.29, −0.02] |
| names the gold version, when gold names one | 105 | +0.000 [−0.08, +0.08] |
| names an unsupported version, on answered | 181 | +0.017 [−0.01, +0.04] |

Against `ans_dedupe` (so only the extra sources differ): gold in context **+0.045**
[+0.01, +0.08], cited gold −0.022 [−0.09, +0.04], everything else n.s.

**Result.** The retrieval half of the hypothesis holds: 8 more points of answerable
questions get a gold source into context. The generation half fails. On the 65 questions
where the baseline already had gold in context, the wider context makes the model cite it
15 points *less* often (significant): the extra, related-looking sources pull its answer
away from the right one. Net, it cites gold no more often than before. Answers also take
30% longer (14.6 s vs 11.2 s mean).

**Decision: reject for this model.** More context helps only if the model can pick the
right source out of it, and a 4B model can't yet. Re-test on Claude, where the ceiling, not
selection, should be the limit; the config is ready.

## ANS-5: a stricter standard for answering (`ans_strict` vs `ans_base`)

**Hypothesis.** ANS-1's main failure is answering unanswerable questions from related but
off-point sources. Telling the model what "not enough" looks like (a similar error, a
different model, general setup) makes it decline those, without declining answerable ones.

**Change.** The `strict` prompt: the versioned prompt plus one rule. Before answering, check
that a source addresses this exact problem and says how it was resolved or works; otherwise
reply `INSUFFICIENT_CONTEXT` (`config/experiments/answer_strict.yaml`). Sources are
unchanged (pinned to the ANS-1 setup).

| metric (candidate − baseline, paired) | n | Δ [95% CI] |
|---|---|---|
| abstention correct (all) | 250 | −0.020 [−0.07, +0.03] |
| abstained, on unanswerable | 116 | **+0.078** [+0.02, +0.15] |
| abstained, on answerable (false abstain) | 134 | **+0.104** [+0.04, +0.18] |
| citations valid, on answered | 168 | +0.012 [−0.02, +0.05] |
| cited a gold source, on answerable | 134 | −0.022 [−0.07, +0.02] |
| cited a gold source, when gold in context | 65 | −0.046 [−0.14, +0.05] |
| names the gold version, when gold names one | 105 | +0.009 [−0.05, +0.07] |
| names an unsupported version, on answered | 168 | +0.006 [−0.02, +0.03] |

**Result.** The model declines more often, but no more selectively: +7.8 points on
unanswerable questions and +10.4 on answerable ones. Of the questions it declines, 49% are
unanswerable (baseline 54%), barely above the 46% that are unanswerable overall. Overall
abstention accuracy doesn't move.

**Decision: reject.** Same pattern as ANS-2: prompt wording moves *how often* this model
abstains, not *whether it can tell* answerable from unanswerable.

## ANS-6: Claude as the answerer (`ans_claude` vs `ans_dedupe`)

**Hypothesis:** the 4B model, not retrieval, limits abstention and citation quality (ANS-2 and
ANS-5 moved the abstention rate but not its accuracy). **Change:** the answer LLM only:
`claude-opus-5-5`, effort medium (`config/experiments/answer_claude.yaml`). Retrieval,
prompt and sources are identical to ANS-3, so gold-in-context is the same per item.

Paired, candidate − baseline, n = 250 (134 answerable):

| metric | Δ [95% CI] |
|---|---|
| abstention correct (all) | **+0.112 [+0.03, +0.20]** |
| abstained, on unanswerable | **+0.578 [+0.48, +0.67]** |
| abstained, on answerable (false abstain) | **+0.291 [+0.19, +0.39]** |
| citations valid, on answered | **+0.070 [+0.02, +0.13]** |
| cited a gold source, on answerable | **+0.134 [+0.07, +0.21]** |
| cited a gold source, when gold in context | **+0.257 [+0.13, +0.39]** |
| names the gold version | +0.038 [-0.05, +0.11] |
| LLM judge, on answerable | **+0.108 [+0.05, +0.17]** |

Judge score split by whether retrieval found a gold source (answerable items):

| | gold in context (n=70) | gold not in context (n=64) | when it answers |
|---|---|---|---|
| Qwen3-4B (`ans_dedupe`) | 0.41 | 0.11 | 0.32 (n=110) |
| Opus 5.5 (`ans_claude`) | 0.64 | 0.08 | 0.70 (n=71) |

**Result:**
- **The hypothesis holds for abstention.** Opus declines 78% of unanswerable questions;
  the 4B model declines 21%.
- **It declines more answerable questions too (47%).** Most of those are items where
  retrieval missed the gold source: on them both models score about 0.1, and declining is
  the honest answer.
- **Opus is much more accurate when it answers** (0.70 vs 0.32 judge score). It also cites
  the gold source far more often when one was retrieved.
- **Version naming didn't change.** Both models get the version from the same metadata.

**Decision:** recorded as a measured comparison, not a default change. The local model
stays the default (free, reproducible offline); Claude is one config switch. The finding
sets the next step: **retrieval recall (gold in context: 0.52) is now the binding
constraint**, not the answer model.

## ANS-7 / ANS-8: an LLM picks the sources from a deeper pool (pre-registered)

**Why:** ANS-6 showed retrieval is now the ceiling. A gold source is among the 8 default
sources (3 docs, 3 threads, 2 releases) for 52% of answerable questions. Deeper in the same
BM25 lists it is much more often present (answerable items, docs pages deduped, own thread
excluded):

| list | @1 | @3 | @5 | @10 | @20 | @30 |
|---|---|---|---|---|---|---|
| docs | 0.16 | 0.22 | 0.25 | 0.28 | 0.28 | 0.28 |
| threads | 0.02 | 0.05 | 0.07 | 0.10 | 0.10 | 0.12 |
| release notes | 0.27 | 0.37 | 0.41 | 0.52 | 0.62 | 0.66 |
| any list | 0.42 | 0.54 | 0.62 | 0.76 | 0.84 | 0.90 |

**Change:** `claude-haiku-5-5` sees a pool of 10 docs pages, 10 threads and 20 releases (up to
40 candidates), each as its title, versions and fix release plus a 600-character excerpt
(the lines closest to the question). It returns the useful ones, best first
(`src/vllm_rag/rag/source_select.py`). The context size stays at 8 sources: the selection is
topped up from the default picks. *(Correction, ANS-8b: the default path itself gets only 7
sources on 29 of 250 items, so this wasn't fully size-matched. The matched control is
ANS-8b, and the result holds.)*

**Runs:** ANS-7 = `answer_select` (Qwen3-4B answers) vs ANS-3 (`ans_dedupe`).
ANS-8 = `answer_claude_select` (Opus answers) vs ANS-6 (`ans_claude`). Both are paired over
the same 250 questions.

**Decided before running (2026-11-13):**
- **Primary metric:** gold in context, on answerable items.
- **Secondary:** the judge score, cited gold, and abstention correctness.
- **Adopt the selector for the Claude config** if gold in context rises with a CI excluding 0
  and the judge score doesn't fall (CI upper bound ≥ 0). The local default stays offline;
  the selector needs the API, so for the 4B model it is reported, not made the default.

### ANS-8 result: Opus with LLM-selected sources (`ans_claude_select` vs `ans_claude`)

Paired, n = 250 (134 answerable):

| metric | ANS-6 | ANS-8 | Δ [95% CI] |
|---|---|---|---|
| **gold in context** (primary) | 0.52 | 0.63 | **+0.112 [+0.05, +0.18]** |
| LLM judge, on answerable | 0.37 | 0.49 | **+0.116 [+0.07, +0.17]** |
| cited a gold source | 0.42 | 0.53 | **+0.112 [+0.05, +0.17]** |
| names the gold version | 0.45 | 0.59 | **+0.143 [+0.07, +0.22]** |
| abstention correct (all) | 0.65 | 0.70 | **+0.052 [+0.01, +0.10]** |
| abstained, on answerable (false abstain) | 0.47 | 0.31 | **−0.164 [−0.24, −0.10]** |
| abstained, on unanswerable (recall) | 0.78 | 0.71 | **−0.078 [−0.13, −0.03]** |

**How it helps:** the selector put a gold source into the context on 17 answerable questions
and removed one on 2. Every selector reply parsed. It picked 3.9 of about 37 candidates on
average; the rest of the 8 slots were topped up from the default picks. With better
sources, Opus declines far fewer answerable questions. It also declines somewhat fewer
unanswerable ones, the price of seeing more plausible-looking sources.

**Decision (pre-registered rule): adopt for the Claude config.** Gold in context rose with a
CI excluding 0, and the judge score rose too. The recommended Claude setup is now
`config/experiments/answer_claude_select.yaml`. `answer_claude.yaml` stays unchanged so
ANS-6 still replays.

**Caveat:** without a detected version, docs pages exist once per version, so the 20 docs
records retrieved may hold fewer than 10 distinct pages. The docs part of the pool can be
smaller than configured; the mean pool was 37.4 of 40.

### ANS-7 result: the 4B model with LLM-selected sources (`ans_select` vs `ans_dedupe`)

Same selections as ANS-8: the selector prompt doesn't depend on the answer model, so the
Haiku picks were served from the cache. Paired, n = 250 (134 answerable):

| metric | ANS-3 | ANS-7 | Δ [95% CI] |
|---|---|---|---|
| **gold in context** (primary) | 0.52 | 0.63 | **+0.112 [+0.05, +0.18]** |
| LLM judge, on answerable | 0.26 | 0.31 | +0.045 [−0.01, +0.09] |
| cited a gold source | 0.28 | 0.37 | **+0.090 [+0.01, +0.16]** |
| names the gold version | 0.41 | 0.46 | +0.048 [−0.02, +0.12] |
| abstention correct (all) | 0.54 | 0.58 | +0.040 [−0.00, +0.08] |
| abstained, on answerable (false abstain) | 0.18 | 0.08 | **−0.097 [−0.16, −0.04]** |

**Result:**
- **Retrieval improves exactly as with Opus.** The selection is the same.
- **The 4B model turns the better context into less.** It cites gold more often, but the
  judge gain isn't significant. It also still declines only 18% of unanswerable questions.
  This matches ANS-4: a small model gains little from better context it can't select from
  or reason over.

**Decision (pre-registered):** reported, not made the default. The rule's bar is met (gold in
context up, judge CI upper bound ≥ 0), but the selector needs the API, and the local default
stays offline. With an API key, the recommended setup is Opus with selection (ANS-8), which
gets far more out of the same sources.

## ANS-9: rewriting the query for retrieval (pre-registered, 2026-11-13)

**Why: a loss analysis of ANS-8, with no new model calls.** For the 134 answerable questions:

| where the gold source ended up | share |
|---|---|
| in the pool and selected | 0.60 |
| in the pool, skipped by the selector | 0.19 |
| not in the pool | 0.18 |
| skipped, but restored by the top-up | 0.03 |

- **The skips are mostly correct.** 21 of the 25 skipped gold sources are releases. When the
  release chunk shown contains the gold PR number, the selector picks it 47 of 51 times. When
  it doesn't, the selector skips it 25 of 36 times, rightly, because that chunk doesn't hold
  the fix.
- **The fix is always in the release, but the query doesn't reach it.** In all 36 cases the
  PR is elsewhere in the same release. Neither BM25 nor dense ranking within the release
  finds it reliably: top-3 chunks catch 12 and 11 of 36, line excerpts at most 9. Release
  bullets are terse ("[Bugfix] GGUF: fix AttributeError …"); questions are long issue
  reports.
- **Record-level "gold in context" is a little generous for releases** for the same reason:
  11 selected release chunks lack the fix line.

**Change:** `claude-haiku-5-5` rewrites each question as one or two release-note-style lines
naming the component, the symptom and the kind of fix. Retrieval runs on the cleaned
question plus the rewrite (appended, so no original terms are lost). The selector and the
answer model still see the original question.

**Stage 1, retrieval only** (Haiku calls only), on answerable items:
- gold in the selection pool (was 0.82);
- release chunk shown contains the gold PR, for gold releases in the pool (was 51 of 87).

**Rule, fixed before running:**
- **Stage 2 runs only if gold-in-pool rises.** Stage 2 is the full Opus run, ANS-9 vs ANS-8,
  paired.
- **Adopt only if** the judge score rises with a CI excluding 0, or gold in context rises
  with a CI excluding 0 and the judge doesn't fall (CI upper bound ≥ 0).

**Caveat for all ANS results:** every answer experiment is decided and reported on the same
250 labelled questions; there is no separate answer dev set. The decision rules are recorded
in advance and few changes were adopted, but the absolute numbers are somewhat optimistic.

### ANS-9 stage 1 result: no meaningful retrieval gain; closed

`uv run vllm-rag eval rewrite-retrieval` (`reference/rewrite_retrieval_result.json`), 134 answerable:

| | without rewrite | with rewrite |
|---|---|---|
| gold in the selection pool | 0.821 | 0.836 |
| gold releases in pool whose shown chunk has the gold PR | 51 of 87 | 56 of 86 |

Gold in pool: **+0.015 [−0.030, +0.060]**. 6 questions gained, 4 lost.

**Decision: stage 2 not run; the experiment is closed.** The rule makes a rise a gate for
stage 2, not a reason to run it. A net change of 2 items in the pool can't plausibly carry
the adoption bar, a CI excluding 0 on gold in context or the judge, so the ~$5 Opus run
would buy no information. The code stays behind `answer.query_rewrite.enabled` (off).

**What this leaves:** the remaining losses are in finding the fix line inside a long release
(the chunk shown) and in the 18% of questions whose gold isn't in the pool. A rewrite of the
query alone doesn't change either. Releases chunked per bullet, with the PR title as its own
field, or an index of release-note entries keyed by PR, are the more promising next steps.
Both are indexing changes, not prompt changes.

## ANS-10: show a release's best-matching bullets, not its best chunk (pre-registered, 2026-11-13)

**Why:** ANS-9 showed the gold PR is always somewhere in the gold release, but the 128-token
chunk shown for it holds the fix for only 51 of the 87 gold releases in ANS-8's pools. An
offline test, with no model calls, splits each release into bullets (prefixed by their section
heading) and ranks them by BM25 against the cleaned question, within that release only:

| view of a release | holds the gold PR | mean length |
|---|---|---|
| best 128-token chunk (now) | 51 / 87 | 283 chars |
| top-3 bullets | **69 / 87** | 610 chars |
| top-5 bullets | 69 / 87 | 1,081 chars |
| top-8 bullets | 73 / 87 | 1,712 chars |

**Change:** wherever a release-notes source appears, it shows its top 3 bullets instead of its
best chunk: in the selector's candidate list and in the answer model's numbered sources
(`answer.release_bullets: 3`). Which releases are retrieved doesn't change.
**Confound, stated:** release sources get about 2× longer, roughly +650 characters of context
per answer with 2 release sources.

**Run:** ANS-10 = `answer_claude_bullets` (ANS-8 + release bullets) vs ANS-8, paired, n = 250.

**Rule, fixed before running:**
- **Adopt** if the judge score rises with a CI excluding 0; or if "cited a gold source"
  rises with a CI excluding 0 and the judge doesn't fall (CI upper bound ≥ 0).
- **Otherwise** report and keep ANS-8.

### ANS-10 result: borderline; not adopted under the rule

Paired vs ANS-8, n = 250 (134 answerable):

| metric | ANS-8 | ANS-10 | Δ [95% CI] |
|---|---|---|---|
| LLM judge, on answerable | 0.489 | 0.537 | +0.049 [0.000, +0.097] |
| cited a gold source | 0.530 | 0.567 | +0.037 [−0.015, +0.090] |
| gold in context | 0.634 | 0.634 | +0.000 [−0.05, +0.04] |
| abstention correct (all) | 0.700 | 0.712 | +0.012 [−0.02, +0.04] |

Judge verdicts went from 50 correct / 31 partial / 12 incorrect to 57 / 30 / 8.

**Decision at the time: not adopted** (superseded: re-tested once on a fresh set and adopted;
see ANS-10b below). The judge CI's lower bound is exactly 0, so it doesn't exclude 0,
and cited gold isn't significant either. ANS-8 stays the recommended setup. This is the most
promising direction measured but not adopted: every point estimate moves the right way, and
the mechanism is verified offline (the fix line is shown for 69 instead of 51 of 87 gold
releases). A larger answer set would settle it. The code stays behind
`answer.release_bullets` (0 = off).

## ANS-10b: ANS-10 on a fresh question set (pre-registered, 2026-11-15)

**Why:** ANS-10 came out exactly at the line on the 250 labelled questions (judge +0.049,
CI lower bound 0.000). Re-testing on the same questions would only add noise-fitting, so the
question is settled once, on questions no experiment has seen.

**Fresh set.** 250 more eval candidates (issues/discussions created after the eval cutoff),
drawn with the same stratified sampler from the candidates not already in the first set, seed
20261115, written to `data/eval_fresh/`. They are labelled the same way as the first set:
Claude labelling agents working from the corpus with `docs/labelling.md` as their guide,
before any answer is generated on them. The labellers don't see any model answer.

**Runs:** `fresh_claude_select` (ANS-8 config) and `fresh_claude_bullets` (ANS-10 config) on
the fresh set, each run once; then the same judge (`claude-sonnet-5-5`, effort low).

**Rule, fixed before labelling:**
- **Primary, fresh set only:** the ANS-10 rule unchanged. Adopt ANS-10 if the judge score
  rises with a paired-bootstrap CI excluding 0; or if "cited a gold source" rises with a CI
  excluding 0 and the judge CI upper bound is ≥ 0. Otherwise ANS-8 stays recommended.
- **Reported, not decisive:** the pooled 500-question comparison, and every other metric.
- **Power, stated up front:** with about 130 answerable fresh questions, the CI is about as
  wide as before (±0.05). If the true gain is the +0.05 seen first, this test excludes 0
  only about half the time. A miss would mean "not shown", not "no effect".
- **Budget:** about $15 of API spend (Opus answers dominate), within the $50 cap; the run
  stops at the cap.

### ANS-10b result: adopted

**The fresh set.** 250 questions, labelled by five Claude agents before any answer ran
(`reference/labels_fresh.csv`, committed first). One labeller cited releases whose notes don't
name the fix; all five were told the first set's rule (a release is gold only if its notes list
the fix) mid-run, and every row was re-checked against it. 112 are answerable, 138 not (first
set: 134 / 116). Spend for both runs and the judge: $16.01.

Paired, ANS-10 vs ANS-8, fresh set, n = 250 (112 answerable):

| metric | ANS-8 | ANS-10 | Δ [95% CI] |
|---|---|---|---|
| **LLM judge, on answerable** | 0.420 | 0.518 | **+0.098 [+0.04, +0.16]** |
| cited a gold source | 0.518 | 0.554 | +0.036 [−0.03, +0.10] |
| names the gold version, when gold names one (n = 90) | | | **+0.100 [+0.02, +0.19]** |
| gold in context | 0.652 | 0.652 | +0.000 [−0.06, +0.06] |
| abstention correct (all) | 0.648 | 0.660 | +0.012 [−0.03, +0.06] |
| false abstain, on answerable | | | −0.062 [−0.12, +0.01] |
| abstains on unanswerable | | | −0.029 [−0.09, +0.04] |

**Decision: adopted.** The judge CI excludes 0, which meets the primary rule.
`config/experiments/answer_claude_bullets.yaml` is now the recommended Claude setup.

What the judge score is made of (fresh set, verdict ANS-8 → ANS-10, answerable): 10 partial →
correct, 6 abstained → correct, 2 abstained → partial, 1 incorrect → correct, 1 incorrect →
partial; against 3 abstained → incorrect, 2 incorrect → abstained, and 4 downgrades (correct →
partial, correct → abstained, partial → abstained, partial → incorrect). 83 are unchanged. Two of the partial →
correct items were read by hand: on #21954 the bullet view surfaced the v0.10.2 entry, and
ANS-10 named that release as the fix where ANS-8 described only today's behaviour; on #19056
both named v0.11.0, and ANS-8 added a speculative v0.19.0 target. The mechanism matches the
offline test: the fix line is shown, so the right release gets named (+0.10 on naming the gold
version).

**Label check, after the decision.** The same model audit as the first set
(`claude-sonnet-5-5`, all 250 rows, $1.74; `reference/audit_llm_fresh_result.json`) agrees
with 0.94 of the answerable calls (first set 0.97), 0.90 of the gold sources (0.91) and 0.91
of the gold answers on answerable rows (0.90). Dropping the 12 answerable questions it flags
leaves the result unchanged: judge +0.105 [+0.045, +0.175] on the other 100.

**Reported, not decisive:**
- **Pooled over both sets** (245 answerable): judge +0.069 [+0.033, +0.106].
- **The cost:** ANS-10 answers more. False abstains fall (−0.062) and it declines slightly
  fewer unanswerable questions (−0.029); neither is significant. Three questions it now gets
  wrong were declined before.
- **Generalisation of ANS-8 itself:** on the fresh set ANS-8 has gold in context 0.65 (first
  set 0.64) but a judge score of 0.42 (first set 0.49) and abstention accuracy 0.65 (0.70).
  Retrieval holds up on new questions; the answer-level numbers on the first set were
  somewhat optimistic, as the README warned. The fresh set's labels also differ a little
  (the release rule was applied strictly, and there are fewer answerable rows).

## ANS-8b: a context-size-matched control for ANS-8 (found in code review; pre-registered)

**The problem.** An independent code review found that the ANS-8 comparison wasn't fully
size-matched, contrary to what ANS-7/8 state.
- **The default path gets fewer sources sometimes.** It takes `retrieval.k` = 10 records per
  list, then dedupes docs pages. When those 10 docs records cover only 2 distinct pages
  (several versions of the same pages), the item gets 7 sources.
- **That happens on 29 of 250 items** (17 answerable) in ANS-3 and ANS-6.
- **The selection path always reaches 8,** because it tops up from 20-deep lists.
- So part of ANS-8's gain could be a third docs slot on those items.

**Control:** `answer_claude_fill`, the ANS-6 setup with each list filled from the same
20-deep lists (`answer.fill_from_pool_depth`). Every item gets 8 sources, and the other 221
items' prompts are unchanged. ANS-8 is re-tested against this control.

**Rule, the same as ANS-8's:** ANS-8 stays adopted if gold in context rises with a CI excluding
0 and the judge doesn't fall, or if the judge rises with a CI excluding 0. Otherwise it is
downgraded to "measured".

### ANS-8b result: the gain is from selection, not the extra slot; ANS-8 stays adopted

The control changed 27 of 250 prompts. Against ANS-6 it moves almost nothing: gold in context
+0.000 and judge +0.004 [−0.01, +0.02]. The third docs slot on the short items held no gold
source. ANS-8 vs the size-matched control (paired, n = 250, 134 answerable):

| metric | control (ANS-8b) | ANS-8 | Δ [95% CI] |
|---|---|---|---|
| gold in context | 0.522 | 0.634 | **+0.112 [+0.05, +0.18]** |
| LLM judge, on answerable | 0.377 | 0.489 | **+0.112 [+0.06, +0.16]** |
| cited a gold source | 0.418 | 0.530 | **+0.112 [+0.05, +0.17]** |
| abstention correct (all) | 0.652 | 0.700 | **+0.048 [+0.00, +0.09]** |

**Decision: ANS-8 stays adopted.** The selection effect is unchanged against the matched
control. The ANS-7/8 claim that the comparison "changes which sources are shown, not how
many" was wrong for 29 items in the baseline; it is corrected here and in
`rag/source_select.py`.

## Phase 3 so far: what the answer experiments say

- **Version metadata is the one prompt change that clearly helps** (ANS-2): it doubles how
  often answers name the right release and keeps the model citing its sources.
- **Abstention is a capability limit of the 4B model, not a prompting problem.** Two prompt
  changes (ANS-2, ANS-5) shifted the abstention rate in both directions, and accuracy stayed
  at about 0.55 every time. The next lever is a stronger model (Claude, one config switch)
  or a separate answerability check, not more prompt wording.
- **More context only helps a model that can select from it** (ANS-4). Retrieval ceiling
  gains (ANS-3, ANS-4) didn't turn into more gold citations here.
- **A stronger answer model fixes abstention but not recall** (ANS-6). Opus tells answerable
  from unanswerable questions and is accurate when it answers; with no gold source in
  context, neither model can answer. Retrieval recall is the next lever.
- **Choosing sources from a deeper pool fixes much of the recall gap** (ANS-7/8). Gold in
  context rises from 0.52 to 0.63 at the same context size. Opus turns that into a judge
  score of 0.49 (from 0.37); the 4B model gains little.
- **Showing the fix line inside a release helps further** (ANS-10, settled by ANS-10b on a
  fresh set). Showing a release as its best-matching bullets lifts the judge score by about
  0.1 on new questions, mostly by naming the release that holds the fix.
- **The first set's answer scores are somewhat optimistic.** On the fresh set, retrieval
  holds (gold in context 0.65) but ANS-8's judge score is 0.42, not 0.49.
- **Correctness is LLM-judged, not yet human-validated.** See the deviation note in the
  judge section below.

## Answer correctness: the LLM judge (rules fixed before any judge output)

The deterministic metrics say whether an answer abstained, cited and named versions, not
whether it was right. The judge (`src/vllm_rag/evals/judge.py`) compares each answer with
the gold answer (the maintainers' resolution) on a three-point scale.

**Fixed in advance (2026-11-12, before any judge call):**
- **Model:** `claude-sonnet-5-5`, effort low. This is a different model from the Claude
  answer config (`claude-opus-5-5`), which limits self-preference. Every verdict is cached
  and exported like the answers.
- **Scope:** answerable items only. An abstention on one scores 0 with no judge call.
  Unanswerable items get no score; the abstention metrics cover them.
- **Scale:** correct = 1, partial = 0.5, incorrect = 0 (`judge_score`). The rubric is the
  judge's system prompt, unchanged after this point.
- **Inputs:** question, gold answer and answer, but not the sources. Grounding is measured
  by the citation metrics.
- **Calibration:** a human grades a seeded, blind sample of 30 answers from `ans_dedupe`
  (`eval judge-sheet`, no judge output shown). Judge scores are reported only if Cohen's
  κ with the human grades is at least **0.6** (`eval judge-agreement`). Below that, the
  metric is dropped, not tuned on the same sample.
- **Also checked:** a 30-row human audit of the model-made labels (`eval audit-sample`).
  The judge grades against those labels, so label quality bounds it.

```bash
uv run vllm-rag eval judge ans_dedupe            # needs ANTHROPIC_API_KEY; adds judge_score
uv run vllm-rag eval judge-agreement ans_dedupe  # after the sheet is graded
```

**Deviation from the plan (2026-11-12, recorded before any agreement number was computed):**
- **Blind grading was replaced by a review of the judge's verdicts.** The grader graded 4
  answers blind. The grader is not a vLLM domain expert. For the other 26, they chose to
  review the judge's verdicts and reasons, shown pre-filled, and to change any that looked
  wrong.
- **Those 4 blind grades are slightly contaminated.** They are also the worked examples in
  the grading guide, which included suggested grades. The grader still disagreed with the
  suggestions on 3 of the 4.
- **A κ over the reviewed rows would be inflated by anchoring**, so it is not reported as
  validation. The report gives two things instead:
  1. Agreement on the 4 blind rows, as anecdote only, since n is far too small for κ.
  2. The override rate on the 26 reviewed rows.
- **`judge_score` is labelled "LLM-judged, spot-reviewed by a non-expert", not
  human-validated.** The κ ≥ 0.6 bar was not tested.
- **The label audit was not done.** It needs domain knowledge to check sources.

**Result of the review (2026-11-12):**
- **Blind rows (4):** the grader and the judge agreed exactly on 1 of 4. The other 3 were
  partial-vs-incorrect near misses. Two went the judge's way as the harsher grade and one
  the other way. n = 4 is an anecdote, not a measurement.
- **Reviewed rows (26):** the grader changed none of the judge's pre-filled verdicts. That
  is weak evidence of no gross errors, from a non-expert who saw the judge's answer first.
- **`eval judge-agreement` prints κ = 0.83 over all 30.** That number is inflated by
  anchoring on the 26 reviewed rows and is **not** reported as validation.

Status: the judge has run on all six answer runs (ANS-1 to ANS-6). Every verdict replays
offline from `reference/llm_responses.jsonl.gz`. `judge_score` stays labelled LLM-judged
and not human-validated.
