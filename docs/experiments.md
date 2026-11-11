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

**Caveat on selection bias.** There's no separate dev/test split yet, so every decision
below was made on the same items it's reported on. Each experiment tested one pre-stated
hypothesis rather than sweeping parameters, which limits the optimism. Before any parameter
*tuning* (fusion weights, k, thresholds) the sets need a dev/test split. Your hand-labelled
set (`data/eval/label_sheet.csv`) is the intended held-out test.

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
re-tested against the hand-labelled real set.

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
optimize toward my own templates. Deferred until the hand-labelled real-question set can
arbitrate. The principled follow-up is query-type routing (short keyword lookups →
BM25-heavy; long natural-language questions → equal weights), validated on real questions.

---

## Current state (v2) and open questions

| set | best retriever (v2) | MRR@10 |
|---|---|---|
| docs_link | dense, per_source | 0.248 |
| engine_args_version | bm25, per_source+version | 0.775 |
| release_lookup | bm25, per_source | 0.992 |

- **Hybrid (equal-weight RRF) is never the best.** BM25 wins on the templated synthetic sets,
  which are lexical by construction, and dense wins on real questions. Weighting or routing by
  query type is the obvious next step, but it's a tuned choice, so it waits for a dev/test split.
- **`docs_link` is the hard, realistic set.** Even the best setup puts the linked page in the
  top 10 for under half of the questions. Part of that is label noise: a maintainer links one
  page, but several could answer the question. The hand-labelled set will tell us how much.
