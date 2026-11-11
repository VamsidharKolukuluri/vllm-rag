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
| `labelled` | 134 (+116 unanswerable) | real post-cutoff questions, model-labelled, human audit pending | every corpus source a good answer would cite (docs, threads, release notes) |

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
  (`eval audit-sample`, `eval audit-score`).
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
