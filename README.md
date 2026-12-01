# vllm-rag

A version-aware question-answering assistant for [vLLM](https://github.com/vllm-project/vllm),
built around careful evaluation. It answers real vLLM GitHub issues from vLLM's docs (at every
pinned release), release notes and past resolved issues. It cites its sources, says which
release fixes the problem for the user's version, and declines when the sources don't
contain an answer.

**The problem.** Answers about a fast-moving project are version-specific: a flag, default or
bug differs between 0.8.5 and 0.10.1. Generic RAG over the latest docs gives the user an
answer for the wrong version, or invents one. This project measures how often that happens
and what fixes it.

## Results at a glance

The main numbers are on **250 real GitHub issues filed after the corpus cutoff** (a held-out set:
133 answerable from the corpus, 117 not), with paired bootstrap 95% CIs. Every number
replays exactly from committed artifacts (`scripts/reproduce.sh`), with no model or API key.
The labels include 8 fixes applied after a model audit (see Known gaps); every experiment
decision was made earlier, on the original labels, and none changes under the fixes.

| setup | right source in context | judge score (answerable) | declines unanswerable | declines answerable (wrongly) |
|---|---|---|---|---|
| Qwen3-4B, local (ANS-3, default) | 0.53 | 0.26 | 0.21 | 0.18 |
| Claude Opus 5.5, same sources (ANS-6) | 0.53 | 0.38 | 0.79 | 0.47 |
| Opus 5.5 + LLM-selected sources (ANS-8) | 0.64 | 0.49 | 0.71 | 0.30 |
| ANS-8 + release notes shown as their best-matching bullets (ANS-10, recommended) | **0.64** | **0.54** | 0.71 | 0.29 |

**On a second, fresh set** of 250 questions (112 answerable), labelled before any answer ran
and used once, to settle ANS-10 (ANS-10b):

| setup | right source in context | judge score (answerable) | declines unanswerable | declines answerable (wrongly) |
|---|---|---|---|---|
| ANS-8 | 0.65 | 0.42 | 0.63 | 0.33 |
| ANS-10 (recommended) | 0.65 | **0.52** | 0.60 | 0.27 |

Retrieval holds up on new questions. Answer scores are lower than on the first set, which
was also used for decisions, so read the first-set judge scores as somewhat optimistic.

What the experiments showed (details in [docs/experiments.md](docs/experiments.md)):
- **Structure beats models for retrieval.** Per-source result lists, a docs filter for the
  user's version and finer chunking of release notes took MRR@10 on the held-out set from
  0.20 to 0.49. A bigger embedding model, a cross-encoder reranker and fusion weights didn't
  help significantly.
- **Version metadata in the prompt doubles correct release naming** (0.18 → 0.38 on the 4B model).
- **A small local model can't tell answerable from unanswerable questions.** Prompt changes
  only moved how often it declines, never its accuracy (about 0.55). Opus can tell them apart.
- **Retrieval recall was then the ceiling.** With no correct source retrieved, both models
  score about 0.1. A model choosing 8 sources from a 40-candidate pool raised recall from
  0.53 to 0.64 and the judge score from 0.38 to 0.49 (both CIs exclude 0). A code review found
  the baseline sometimes got 7 sources instead of 8; against a size-matched control (ANS-8b)
  the gain is unchanged (+0.113 on both).
- **Not everything works, and the failures are logged.** More sources for the small model
  (ANS-4), a stricter abstention prompt (ANS-5) and a release-note-style query rewrite
  (ANS-9, +0.015 recall, n.s.) were measured and rejected.
- **Showing the fix line, not just the right release, pays off.** Showing each release as its
  3 best-matching bullets instead of its best 128-token chunk (ANS-10) came out exactly at the
  line on the first set (judge +0.049, CI lower bound 0). Rather than re-test on the same
  questions, it was re-run once on a fresh, pre-labelled set: judge +0.098 [+0.04, +0.16], and
  the right release is named more often (+0.10). It is adopted.

**What makes the numbers trustworthy:**
- **Paired comparisons**, refused unless the eval items match.
- **A leakage guard:** a question's own thread is never a source.
- **Decision rules recorded before each run.** Rejected experiments are kept in the log.
- **Replayable model calls:** every LLM call is cached by prompt hash and committed, so a
  reviewer re-scores everything offline.
- **Stated limits:** the labels are model-made and checked by a second-model audit, the judge
  is only spot-checked by a non-expert, and both are recorded as such (see Known gaps).
  There is no separate answer dev set: the answer experiments are decided and reported on the
  same 250 questions. Few changes were adopted, all by pre-recorded rules, but treat the
  absolute numbers as somewhat optimistic.

### Example (recorded run, recommended setup: ANS-10)

> **Question** (issue #19173, user on vLLM 0.8.5): *AttributeError: 'PosixPath' object has no
> attribute 'startswith' when loading a model.*
>
> **Answer:** **The v0.10.1 release fixes this error for GGUF models, so upgrade from 0.8.5 to
> v0.10.1 or newer.** The release notes list "[Bugfix] GGUF: fix AttributeError: 'PosixPath'
> object has no attribute 'startswith' (#21579)" [7].
>
> That fix is GGUF-specific. If your model isn't GGUF, the sources don't confirm it covers
> your case.
>
> **Possible workaround on 0.8.5 (unconfirmed):** pass the model and tokenizer as plain strings
> rather than `pathlib.Path` objects, e.g. `LLM(model=str(path))`. […] That this also fixes the
> `PosixPath` case is my inference from those reports, not something the sources state.
>
> Sources: 8 given (3 docs pages, 3 issues, 2 releases); [7] = release notes v0.10.1, shown as
> its best-matching bullets, which is the gold source. Judge verdict: correct.

And for a question the corpus can't answer (issue #22182, "docs site loads slowly"):

> `INSUFFICIENT_CONTEXT: None of the sources cover how fast the vLLM documentation site loads
> or why it might have slowed down; they deal only with inference performance and other doc
> content.`

**Status:**
- **Phase 1, corpus ingestion:** done.
- **Phase 2, retrieval and its evals:** done.
- **Phase 3, the answer layer:** done. That covers the answer evals, an LLM judge,
  model-selected sources, release bullets (adopted after a fresh-set re-test) and a model
  audit of the labels.
- **Agent access (MCP):** done. The retrieval is served as tools to any MCP client (Claude
  Code, Cursor, Codex, Gemini CLI...); see [Use it from a coding agent](#use-it-from-a-coding-agent-mcp).
- **Web UI:** done. `vllm-rag serve` runs a local page to ask questions and browse the
  recorded answers and results; see [Web UI](#web-ui).
- **Open:** a blind check of the judge by a vLLM-literate grader.

## Quickstart

```bash
# Python 3.11+ is provisioned by uv
uv sync
export GITHUB_TOKEN=ghp_...        # classic or fine-grained; public read access is enough

uv run vllm-rag ingest all          # full build (first run: ~1h, mostly GitHub API paging)
uv run pytest                       # unit tests, no network
```

Slice run (2 doc tags, 100 issues, 50 discussions; a few minutes):

```bash
uv run vllm-rag ingest all --tags v0.31.0,v0.32.0 --max-issues 100 --max-discussions 50
```

Rebuild from the cache with no network (e.g. after changing cleaning rules):

```bash
uv run vllm-rag ingest --offline all
```

Individual sources: `ingest docs`, `ingest releases`, `ingest issues`, `ingest discussions`,
`ingest eval-pool`. Global options go before the subcommand: `--config`, `--offline`, `-v`.

### Reproducing published numbers

One command, from a fresh clone to verified retrieval numbers:

```bash
GITHUB_TOKEN=... scripts/reproduce.sh     # or OFFLINE=1 scripts/reproduce.sh with an existing data/cache
```

It builds the corpus, then compares each file's record count and sha256 with
`reference/corpus_manifest.json`. It then builds the index, derives the eval sets and runs
every retriever. Finally, `vllm-rag eval verify` checks all 252 metric means against
`reference/v4_summary.json`:
- **Same hardware:** an exact match.
- **Different backends (MPS / CUDA / CPU):** within ±0.01, since float differences can swap
  near-tied dense ranks.

The steps behind the corpus half:

1. Check out the commit that produced them. `config/corpus.yaml` pins the docs tags, the
   snapshot date and the eval cutoff, and its sha256 is in `manifest.json`.
2. Run `uv run vllm-rag ingest all`.
3. Compare `data/corpus/manifest.json`. The manifest has no wall-clock fields, so two builds
   from the same inputs are byte-identical.

Docs and release notes reproduce exactly from git tags and immutable releases. GitHub
threads are clipped to the snapshot date: issues created or closed after it, comments
posted after it, and PRs merged after it are all ignored. Edits made *before* the snapshot
can't be undone, though. If someone edits an old comment after you build, a fresh build
can differ. The raw cache (`data/cache/`) is the canonical input, so archive it alongside
results whose exact reproduction matters.

## Corpus (`data/corpus/`)

Phase 1 builds one JSONL file per source (docs at every pinned tag, release notes, resolved
issues, answered discussions) plus the eval candidates and a manifest, all in one shared
schema. What counts as a resolved issue, how docs are rendered (including the engine-args
reference rebuilt from source), noise filtering, version detection and API caching are
described in [docs/corpus.md](docs/corpus.md).

## Phase 2: retrieval and evals

```bash
uv run vllm-rag index build         # chunk + BM25 + dense (~15 min first time on Apple M3; cached after)
uv run vllm-rag eval build-sets     # derive eval sets + write the hand-labelling sheet
uv run vllm-rag eval run --name v2  # BM25 / dense / hybrid x mixed / per-source / per-source+version
uv run vllm-rag eval compare v0_baseline v2   # paired bootstrap deltas between two runs
```

**Chunking** (`rag/chunking.py`)
- Chunks are sized in the embedding model's own tokens (at most 480), not characters. This
  corpus averages about 3 chars/token, so character budgets silently truncated about half the
  chunks for the dense model.
- **Docs** are split per heading section with a "Page > Section > Subsection" breadcrumb. The
  engine-args page becomes roughly one chunk per flag.
- **Issues** get one QA card (question, accepted answer, resolving PR, the release it shipped in),
  plus thread chunks.
- **Release notes** use 128-token chunks; see EXP-1.

**Retrieval** (`rag/indexes.py`)
- Retrievers: BM25 (bm25s + Snowball), dense (`bge-small-en-v1.5`, pinned revision, exact
  search), and hybrid (reciprocal rank fusion).
- Masks are applied *before* ranking, so restricted searches (one source, or one docs version)
  are as deep as unrestricted ones.
- Embeddings are cached by text hash and model revision, so a chunking experiment only
  re-embeds what changed.

**Evals** (`evals/`). Three sets derived automatically, each with its bias documented:
- 179 real questions whose maintainer answer linked a docs page
- 57 version-specific engine-arg questions
- 150 release lookups

Plus **`labelled`**: 250 stratified real questions asked after the eval cutoff (133
answerable, 117 not). This is the held-out test set. The labels are committed in
`reference/labels.csv` and record who made each one. The current labels are model-made,
and a second-model audit checked all 250 (see Known gaps and [docs/labelling.md](docs/labelling.md)).

Metrics are record-level recall@k and MRR@10 with bootstrap 95% CIs, and comparisons between
runs are *paired* and refused unless the eval items match. A question's own issue is always
excluded from its results (leakage guard).

```bash
uv run vllm-rag eval suggest-candidates   # pooled BM25 + dense + thread-linked candidate sources
uv run vllm-rag eval sheet-from-labels    # the sheet rows for exactly the ids in reference/labels.csv
uv run vllm-rag eval apply-labels         # merge reference/labels.csv into the sheet
uv run vllm-rag eval import-labels        # validate -> data/eval/labelled.jsonl
uv run vllm-rag eval audit-sample         # seeded sample of model labels for a human check
```

**Results so far** (MRR@10, v0 → v4; details and CIs in [docs/experiments.md](docs/experiments.md))

| set | v0 hybrid, mixed | best setup now (v4) |
|---|---|---|
| labelled (250 real held-out questions; 133 answerable) | 0.197 | 0.495 (BM25, per-source + version filter) |
| docs_link (real questions) | 0.018 | 0.248 (dense, per-source) |
| engine_args_version | 0.342 | 0.768 (BM25, per-source + version filter) |
| release_lookup | 0.235 | 0.992 (BM25, per-source) |

The biggest wins came from structure, not models:
- returning per-source result lists instead of one mixed top-k
- filtering docs to the version the user names
- chunking list-like release notes finer

## Phase 3: answers

```bash
uv sync --extra local               # local model via MLX (Apple silicon); or --extra claude
uv run vllm-rag ask "Why does Qwen2.5-VL crash with --enforce-eager on 0.9.0?" --show-sources
uv run vllm-rag ask "..." --version 0.10.1                    # answer for a stated version
uv run vllm-rag ask "..." --config config/experiments/answer_claude_bullets.yaml  # recommended: Claude + source selection + release bullets
uv run vllm-rag llm-spend                                     # estimated API spend so far, vs the $50 cap
```

**How an answer is built** (`rag/answer.py`)
- Retrieval is the Phase 2 default: per-source BM25 lists, with docs filtered to the user's
  version when the docs cover it. Sources are 3 docs pages (one version per page), 3
  issue/discussion threads and 2 release notes, numbered docs first.
- Each source carries the versions it applies to and, for issues, the release that shipped
  the fix. The prompt states the version being answered for and asks for an upgrade
  recommendation when the fix is newer.
- The model must cite source numbers and reply `INSUFFICIENT_CONTEXT: …` when the sources
  don't answer the question.
- **Optional source selection** (`rag/source_select.py`, `answer.llm_rerank`):
  `claude-haiku-5-5` sees about 40 candidates (10 docs pages, 10 threads, 20 releases), each
  with a short excerpt, and picks the ones likely to hold the fix. The selection is topped up
  to the same 8 sources. This is ANS-7/8, and it's on in the recommended Claude config.
- **Release bullets** (`rag/release_view.py`, `answer.release_bullets`): a release-notes
  source is shown as its 3 bullets that best match the question (BM25 within that release,
  each prefixed by its section heading) instead of its best chunk, both to the selector and to
  the answer model. This is ANS-10, on in the recommended config.

**LLM backends** (`llm/`):
- **`mlx`** runs a pinned Qwen3-4B-Instruct (4-bit) locally with greedy decoding.
- **`claude`** uses the Anthropic SDK (`claude-opus-5-5`, effort `medium`). Transient
  failures and stalled streams are retried.
- **Caching:** every call is cached by model identity and prompt hash in `data/llm_cache/`,
  and `--offline-llm` turns a cache miss into an error instead of a model call.
- **Spending cap:** paid calls stop once the estimated spend recorded in the cache reaches
  `VLLM_RAG_BUDGET_USD` (default $50). Cached responses still replay.

**Answer evals** (`evals/answers.py`) run all 250 labelled questions with deterministic checks:
- abstention;
- citation validity;
- whether a gold source was in context, and whether it was cited;
- whether the answer names the gold version, and whether it names a version that appears in
  no source.

**Correctness** comes from an LLM judge (`evals/judge.py`). `claude-sonnet-5-5`, a different
model from the Opus answerer, grades each answer against the gold answer as correct (1),
partial (0.5) or incorrect (0). Its rules were fixed before its first output.

```bash
uv run vllm-rag eval answers --name ans_base --config config/experiments/answer_base.yaml
uv run vllm-rag eval compare-answers ans_base ans_dedupe
uv run vllm-rag eval judge ans_dedupe            # adds judge_score (cached, replayable)
```

**Reproducing them without the model.** The model's responses (not the prompts) are
committed in `reference/llm_responses.jsonl.gz`. `scripts/reproduce.sh` imports them,
re-scores every answer run with `--offline-llm` and checks the metrics exactly against
`reference/answers/`.

**Results so far** (all 250 labelled questions; metric means, with the paired comparisons
and CIs behind each decision in [docs/experiments.md](docs/experiments.md#phase-3-answer-experiments)).
ANS-1 to ANS-5 use the local Qwen3-4B; ANS-6 swaps in `claude-opus-5-5` with the same
retrieval and prompt; ANS-7/8 add LLM source selection to each. "Judge" is the LLM-judged correctness score (see the caveat below).

| run | abstention correct | abstains, unanswerable | abstains, answerable | gold in context | cited gold | names gold version | judge | decision |
|---|---|---|---|---|---|---|---|---|
| ANS-1 baseline (versioned prompt, 8 sources) | 0.55 | 0.22 | 0.17 | 0.49 | 0.31 | 0.38 | 0.29 | — |
| ANS-2 no version info in prompt | 0.49 | 0.51 | 0.53 | 0.49 | 0.18 | 0.18 | 0.16 | rejected |
| ANS-3 one version per docs page | 0.53 | 0.21 | 0.18 | 0.53 | 0.29 | 0.41 | 0.26 | adopted (default) |
| ANS-4 13 sources | 0.58 | 0.26 | 0.14 | 0.57 | 0.26 | 0.38 | 0.29 | rejected |
| ANS-5 stricter abstention rule | 0.53 | 0.30 | 0.27 | 0.49 | 0.29 | 0.39 | 0.25 | rejected |
| ANS-6 Claude Opus 5.5 as the answerer | 0.65 | 0.79 | 0.47 | 0.53 | 0.42 | 0.45 | 0.38 | measured |
| ANS-7 4B + LLM-selected sources | 0.57 | 0.18 | 0.08 | 0.64 | 0.38 | 0.46 | 0.31 | reported (needs API) |
| ANS-8b control: ANS-6 with every item filled to 8 sources | 0.66 | 0.79 | 0.46 | 0.53 | 0.42 | 0.45 | 0.38 | control |
| ANS-8 Opus + LLM-selected sources | 0.70 | 0.71 | 0.30 | 0.64 | 0.53 | 0.59 | 0.49 | adopted for Claude |
| ANS-10 ANS-8 + release shown as top-3 bullets | 0.71 | 0.71 | 0.29 | 0.64 | 0.57 | 0.62 | 0.54 | adopted after a fresh-set re-test (ANS-10b) |

What this says so far:
- **Version metadata in the prompt** is what makes answers name the right release (0.38 vs 0.18).
- **The 4B model can't tell answerable from unanswerable questions.** Its abstention accuracy
  stays near 0.55 whatever the prompt says; prompts only move how often it declines.
- **Claude can tell them apart.** With the same sources, Opus declines 79% of unanswerable
  questions (4B: 21%). When it does answer, the judge scores it 0.70 (4B: 0.32). Its citations
  are all valid, and it cites a gold source 80% of the time when one was retrieved (4B: 54%).
- **Retrieval is now the ceiling.** When no gold source was retrieved, both models score
  about 0.1 on the judge (4B 0.10, Opus 0.08), and Opus mostly declines instead of
  guessing. When one was retrieved, Opus scores 0.64 and the 4B model 0.41. Gold is in
  context for only 53% of answerable questions, so better retrieval is the next lever.
- **Source selection raises that ceiling.** A model picking the 8 sources from about 40
  candidates puts gold in context for 64%. Opus turns that into a judge score of 0.49
  (from 0.38); the 4B model gains little (0.26 → 0.31, n.s.). Showing each release as its
  best-matching bullets then lifts Opus to 0.54 here, and from 0.42 to 0.52 on the fresh set.
- **The judge score is not human-validated.** It comes from `claude-sonnet-5-5`, a different
  model from the Opus answerer. The planned blind check against human grades was replaced
  by a non-expert review of the judge's verdicts on 30 answers. The reviewer changed none of
  26 pre-filled verdicts; on 4 blind grades they matched the judge on 1, and the other 3 were
  partial-vs-incorrect near misses. Read it as an LLM-judged score; the deviation is recorded in
  [docs/experiments.md](docs/experiments.md#answer-correctness-the-llm-judge-rules-fixed-before-any-judge-output).

## Use it from a coding agent (MCP)

`vllm-rag-mcp` is a [Model Context Protocol](https://modelcontextprotocol.io) server, so any
MCP client (Claude Code, Claude Desktop, Cursor, VS Code, Codex, Gemini CLI) can look up
version-specific vLLM answers while it works. The client is already an LLM, so the tools make
**no LLM calls and need no API key**: they return the evaluated retrieval and let the agent
answer, cite and decide whether to abstain.

| tool | returns |
|---|---|
| `search_vllm(question, version?)` | the 8 sources the answer layer uses (per-source BM25, docs filtered to the user's version, releases as their best-matching bullets), each with its versions, fix release and an id |
| `search_vllm_candidates(question, version?)` | a deeper pool of 40 candidates as 600-char excerpts, for the agent to pick from (ANS-7/8's source selection, with the agent as the selector) |
| `read_vllm_source(source_id, max_chars?)` | a whole issue/discussion with its accepted answer and linked PRs, a release's notes, or a docs page |
| `vllm_corpus_info()` | docs versions covered, release range, record counts and the snapshot date |
| `ask_vllm(question, version?)` | only with `--answer-config`: the full answer pipeline with its own LLM (off by default so the server never spends API budget unasked) |

```bash
uv sync --extra mcp                       # after building the corpus and index (Quickstart)
uv run vllm-rag-mcp --help
# Claude Code picks up the repo's .mcp.json when started in this directory, or register it anywhere:
claude mcp add vllm-rag -- uv run --directory "$PWD" --quiet --extra mcp vllm-rag-mcp
```

**Checked against the evals, with no model calls** (`scripts/mcp_retrieval_check.py`, result in
[reference/mcp_retrieval_check.json](reference/mcp_retrieval_check.json)), on the 250 held-out
questions through the tools' own code path:
- `search_vllm` returns the **same sources, in the same order, as the recorded ANS-3 run for
  250/250 questions**, so its gold-source rate is the published one: 0.53 [0.44, 0.61] of the
  133 answerable.
- `search_vllm_candidates` holds a gold source for **0.80 [0.74, 0.87]**. That is the ceiling
  for an agent that reads the pool and picks; in ANS-8 a model picking 8 sources from this
  same pool reached 0.64. The tools are built for that loop: search, then widen, then read.

Not measured yet: end-to-end answer quality of an agent using these tools vs. the same agent
without them. That needs paid agent runs on the eval set and is left for a budgeted follow-up.

## The same retrieval in LangChain

`src/vllm_rag/lc/` rebuilds the retrieval stack from stock LangChain components and scores it
on the same 519 questions, with the same scoring code, paired against the recorded hand-built
run. Chunks, embedding model and document vectors are identical on both sides, so the
differences come from the retrieval components alone.

| step | hand-built (`rag/`) | LangChain (`lc/`) |
|---|---|---|
| lexical | bm25s, stopwords + Snowball stemming | `BM25Retriever` (rank_bm25) |
| dense | exact numpy search | `Chroma` (HNSW) + `HuggingFaceEmbeddings` |
| hybrid | reciprocal rank fusion | `EnsembleRetriever` |
| source filter | mask applied before ranking | one BM25 index per source group; Chroma `where` |
| leakage guard | excluded record ids | a `BaseRetriever` wrapper; Chroma `$nin` |

```bash
uv sync --extra langchain
uv run vllm-rag lc eval --reference     # ~1 min to fill Chroma, ~20 min to score; resumable
uv run vllm-rag lc ask "Is the Harmony streaming tool-call bug fixed?"   # LCEL chain, needs ANTHROPIC_API_KEY
```

MRR@10 on the 133 answerable held-out questions (`labelled`, per-source lists). Δ is LangChain
minus hand-built on the same questions, with a paired bootstrap 95% CI. All four sets, both
variants and recall@5 are in [reference/langchain_compare.md](reference/langchain_compare.md).

| retriever | LangChain | hand-built | Δ MRR@10 |
|---|---:|---:|---:|
| dense (Chroma) | 0.438 | 0.438 | 0.000 [0.000, 0.000] |
| BM25, LangChain's default tokenizer | 0.278 | 0.495 | −0.216 [−0.296, −0.136] |
| BM25, same tokenizer as hand-built | 0.466 | 0.495 | −0.029 [−0.063, +0.004] |
| hybrid, default tokenizer | 0.406 | 0.474 | −0.068 [−0.137, −0.001] |
| hybrid, same tokenizer | 0.469 | 0.474 | −0.005 [−0.025, +0.015] |

What the comparison shows:
- **Dense retrieval ports exactly.** `HuggingFaceEmbeddings` reproduces the stored vectors
  (cosine 1.0 on 200 sampled chunks), and Chroma's approximate top 10 overlaps exact search by
  99.1%. Per-source dense scores are identical on all four sets.
- **The default BM25 tokenizer is the expensive default.** `BM25Retriever` splits on
  whitespace, with no lowercasing, stopwords or stemming. That costs 0.22 MRR on the real
  questions and takes the engine-argument set from 0.454 to 0.000 in the mixed list. Passing
  the hand-built tokenizer as `preprocess_func` recovers it to within noise on the per-source
  lists of both real-question sets. A small gap stays on the synthetic sets (−0.09 on engine arguments), where the two
  BM25 variants (Okapi and bm25s's default) rank near-ties differently.
- **It is not always worse.** On release lookups in one mixed list, the default tokenizer
  beats the hand-built one (+0.040 for BM25, +0.134 for hybrid): my reading, not tested, is that those
  questions quote release notes nearly word for word, so exact tokens match them best.
- **BM25 speed.** `BM25Retriever` takes 590 to 780 ms per query over all 81,806 chunks,
  against about 2 to 3 ms for bm25s, because rank_bm25 scores every document in Python.
- **What the stock components do not give you.** `BM25Retriever` has no filter argument, so
  source lists need one index per group and the leakage guard needs a wrapper retriever. The
  docs version filter is not ported, and the `lc ask` chain is a demonstration: the evaluated
  answer pipeline (version-aware prompt, one version per docs page, citation checks,
  abstention) stays in `rag/answer.py`.

## Web UI

`vllm-rag serve` starts a local page on 127.0.0.1 for asking questions and seeing what the
pipeline does. It calls the same code as the CLI and the MCP server, needs no extra
dependencies (stdlib HTTP server, plain HTML/CSS/JS, no build step, nothing loaded from the
internet) and works without an API key.

![The Ask tab: sources grouped by type with version labels and fix releases, and a streamed answer](docs/web_ui_ask.png)

- **Ask.** Type a question or paste an error, and optionally pick your vLLM version. The
  sources appear as soon as retrieval finishes, grouped as docs at a release, past issues and
  release notes. Each shows its version labels, BM25 score, link, and the release that fixed
  it, flagged when that release is newer than yours. With `ANTHROPIC_API_KEY` set, the
  recommended setup (ANS-10: Haiku picks the 8 sources, Opus answers) then streams its answer
  token by token, with clickable citations, the release to upgrade to, or a decline when the
  sources don't cover the question. Without a key the page is retrieval-only and says so.
- **Recorded examples.** The recorded ANS-10 answers on the held-out and fresh sets, each with
  the sources the model saw, its answer, the gold answer and the judge's verdict. They replay
  from the committed model responses, so they need no key.
- **Results.** The answer and retrieval tables, read from the committed `reference/` summaries.

Steps, after the corpus and index exist (Quickstart, then `uv run vllm-rag index build`):

```bash
uv sync                               # the UI needs no extra
uv run vllm-rag serve                 # prints: vllm-rag web UI: http://127.0.0.1:8765/
# open http://127.0.0.1:8765/  (or add --open; --port to change the port; Ctrl+C to stop)
```

To fill the **Recorded examples** tab, replay the recorded runs once (offline, no key). For
the held-out set:

```bash
uv run vllm-rag eval build-sets
uv run vllm-rag eval sheet-from-labels reference/labels.csv
uv run vllm-rag eval apply-labels reference/labels.csv
uv run vllm-rag eval import-labels
uv run vllm-rag eval import-llm-cache reference/llm_responses.jsonl.gz
uv run vllm-rag eval answers --name ans_claude_bullets --config config/experiments/answer_claude_bullets.yaml --offline-llm
uv run vllm-rag eval judge ans_claude_bullets --offline-llm
```

`OFFLINE=1 scripts/reproduce.sh` does this for both sets (and verifies every number); the UI
picks up its `repro_*` runs too.

For streamed answers:

```bash
uv sync --extra claude
export ANTHROPIC_API_KEY=...          # or put it in the gitignored .env
uv run vllm-rag serve                 # --no-llm keeps it retrieval-only even with a key
```

Each question then costs one Haiku and one Opus call, cached in `data/llm_cache/` and counted
against the `VLLM_RAG_BUDGET_USD` cap; asking the same question again replays from the
cache. Closing the page mid-answer stops the model's stream. The server binds to loopback, answers only to `127.0.0.1`/`localhost` Host headers and
accepts only JSON posts, so another website can't make it spend API budget.

**How fast it is** (measured on an Apple M3 on 2026-11-25, warm server, 3 new questions):
sources reach the page in 7–65 ms. With Claude, the selected sources follow in 1.8–5.1 s
(the Haiku selection call) and the first answer token in 2.8–7.1 s (Opus thinks before it
writes); full answers took 3.3–9.9 s. A question the cache has already seen comes back whole, in about 60 ms.

![Recorded examples: a replayed ANS-10 answer with the judge's verdict and the gold answer](docs/web_ui_recorded.png)

## Known gaps
- **`fixed_in` misses one kind of cherry-pick.** Patch-release cherry-picks are matched by
  the PR number in the commit subject (v4). The one known miss is #38083 in v0.18.1, which
  was folded into commits with no PR number.
- **The `labelled` set is model-labelled** (silver labels; `labelled_by` per row). A second
  Claude model audited all 250 and agrees with 97% of the answerable calls, 91% of the gold
  sources and 90% of the scored gold answers. It flagged 18 labels. I checked each against
  the corpus: 4 flags were the auditor's errors, and 14 fixes are proposed in
  `reference/label_fix_proposals.json`. A blind third-model adjudication (Opus, shown the
  current and proposed labels as unmarked A/B) accepted 8 and kept the current label on 6.
  The 8 are applied (`reference/label_fix_decisions.json`; the original labels are kept in
  `reference/labels_before_fixes.csv`) and every run was re-scored: numbers moved by at most
  0.01, and every decision-time conclusion holds. I reviewed all 14 decisions and accepted
  them on 2026-11-17. Applying all 14 instead moves every headline number by at most 0.015
  (`scripts/label_sensitivity.sh`). No
  vLLM-literate human has audited the labels yet; see [docs/labelling.md](docs/labelling.md).
- **The fresh set (ANS-10b) is model-labelled too** (`reference/labels_fresh.csv`), by the same
  process. The same model audit agrees with 94% of its answerable calls, 90% of its gold sources
  and 91% of its scored gold answers; dropping the flagged questions leaves the ANS-10b result
  unchanged (+0.105). No human has audited it. Both arms of ANS-10b are scored against the
  same labels, so a label error mostly affects both, though a wrong gold answer can still happen
  to match one arm's answer better.
- **The judge is spot-checked, not validated.** The planned blind human calibration
  (Cohen's κ ≥ 0.6) wasn't possible without a vLLM-literate grader. A non-expert reviewed the
  judge's verdicts on 30 answers and changed none. Treat judge scores as LLM-judged.
  To run the blind check on the recommended setup (fresh set, no judge output shown):

  ```bash
  uv run vllm-rag eval judge-sheet fresh_claude_bullets --config config/experiments/fresh_claude_bullets.yaml
  # grade human_verdict (correct / partial / incorrect) in
  # data/eval_fresh/answers/fresh_claude_bullets/judge_sheet.csv, then:
  uv run vllm-rag eval judge-agreement fresh_claude_bullets --config config/experiments/fresh_claude_bullets.yaml
  ```
- **Other build-time generated docs content** (metrics tables, attention-backend priority
  tables) still needs vLLM imported to produce. These blocks appear as
  `_[Build-time generated content omitted: …]_` and are listed in
  `metadata.generated_omitted`. Engine args *are* rebuilt; see [docs/corpus.md](docs/corpus.md#docs).
- **API reference** (mkdocstrings) isn't ingested.
- **Discussions.** vLLM moved community Q&A to discuss.vllm.ai (Discourse) in 2025, so
  GitHub Discussions are small (489 total, none created after 2025) and have no accepted
  answers. Ingesting the forum via its JSON API is a possible follow-up.
- **Eval leakage.** Every eval candidate is also present in `issues.jsonl` or
  `discussions.jsonl`. Retrieval evals must exclude the candidate's own record (match by
  `id`).

## Project layout

```
config/corpus.yaml           pinned tags, snapshot date, eval cutoff, filters
src/vllm_rag/cli.py          typer CLI
src/vllm_rag/ingest/
  github_client.py           REST/GraphQL, ETag cache, rate limits
  store.py                   GraphQL entity store + incremental sync
  repo.py                    blobless clone, git archive, commit -> release
  mkdocs_render.py docs.py   docs rendering + dedup
  engine_args.py             engine-args reference rebuilt from source via ast
  releases.py issues.py discussions.py
  noise.py versions.py roles.py
  eval_pool.py manifest.py schema.py config.py
src/vllm_rag/rag/            chunking, indexes (BM25/dense/RRF), query cleaning, reranking, build
src/vllm_rag/rag/answer.py   numbered sources, prompts, citation + abstention parsing
src/vllm_rag/rag/source_select.py  LLM source selection from a deeper pool (ANS-7/8)
src/vllm_rag/rag/release_view.py   a release shown as its best-matching bullets (ANS-10)
src/vllm_rag/mcp_server.py   MCP server: retrieval tools for coding agents (vllm-rag-mcp)
src/vllm_rag/lc/             the retrieval stack in LangChain (BM25Retriever, Chroma, EnsembleRetriever),
                             its paired eval against the hand-built run, and an LCEL answer chain
src/vllm_rag/web/            local web UI (vllm-rag serve): stdlib server + static page, streamed answers
src/vllm_rag/llm/            LLM backends (MLX, Claude), response cache, export/import, spend cap
src/vllm_rag/evals/          eval-set derivation, label sheet round trip, metrics + bootstrap,
                             runner, paired compare, answer evals
  judge.py                   LLM judge, blind grading sheet, Cohen's kappa
  audit_llm.py               model audit of the labels
  adjudicate.py              blind model adjudication of proposed label fixes
.mcp.json                    registers the MCP server with Claude Code for this checkout
config/rag.yaml              Phase 2/3 config (pinned models, chunk sizes, retrieval, answers)
config/experiments/          one small YAML diff per experiment (inherits rag.yaml)
docs/corpus.md               corpus outputs, schema and per-source build rules
docs/experiments.md          experiment log: hypothesis, change, paired result, decision
docs/labelling.md            labelling guide, provenance, and the label audits
reference/                   committed manifests, eval/answer/audit summaries, model responses,
                             proposed label fixes
scripts/reproduce.sh         one command: corpus -> index -> evals -> answers -> judge -> audit -> verify
scripts/claude_runs.sh       the paid Claude steps, with the API key entered at a hidden prompt
scripts/mcp_retrieval_check.py   MCP tools vs. the recorded evals (parity, gold in context/pool)
scripts/rescore_after_relabel.sh  re-score every run after approved label fixes
tests/                       pytest, mocked transport + fixtures, no network
```

## License and attribution

vllm-rag's own code is licensed under the [Apache License 2.0](LICENSE).

This project ingests content from [vLLM](https://github.com/vllm-project/vllm), which is
© the vLLM contributors and licensed under the
[Apache License 2.0](https://www.apache.org/licenses/LICENSE-2.0). Rendered docs and
release notes in the generated corpus are modified derivatives of that material. Issue,
PR and discussion text belongs to its individual authors and is used under GitHub's Terms
of Service. Every record links to its source. See [NOTICE](NOTICE). The generated corpus
is not committed to this repository.
