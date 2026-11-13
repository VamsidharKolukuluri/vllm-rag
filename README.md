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

All numbers are on **250 real GitHub issues filed after the corpus cutoff** (a held-out set:
134 answerable from the corpus, 116 not), with paired bootstrap 95% CIs. Every number
replays exactly from committed artifacts (`scripts/reproduce.sh`), with no model or API key.

| setup | right source in context | judge score (answerable) | declines unanswerable | declines answerable (wrongly) |
|---|---|---|---|---|
| Qwen3-4B, local (ANS-3, default) | 0.52 | 0.26 | 0.21 | 0.18 |
| Claude Opus 5.5, same sources (ANS-6) | 0.52 | 0.37 | 0.78 | 0.47 |
| Opus 5.5 + LLM-selected sources (ANS-8, recommended) | **0.63** | **0.49** | 0.71 | 0.31 |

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
  0.52 to 0.63 and the judge score from 0.37 to 0.49 (both CIs exclude 0). A code review found
  the baseline sometimes got 7 sources instead of 8; against a size-matched control (ANS-8b)
  the gain is unchanged (+0.112 on both).
- **Not everything works, and the failures are logged.** More sources for the small model
  (ANS-4), a stricter abstention prompt (ANS-5) and a release-note-style query rewrite
  (ANS-9, +0.015 recall, n.s.) were measured and rejected. Showing a release as its
  best-matching bullets (ANS-10) moved the judge score from 0.49 to 0.54, with a CI lower bound
  of exactly 0, so by the pre-recorded rule it isn't adopted.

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

### Example (recorded run, Opus + selected sources)

> **Question** (issue #19173, user on vLLM 0.8.5): *AttributeError: 'PosixPath' object has no
> attribute 'startswith' when loading a model.*
>
> **Answer:** **Upgrade to vLLM v0.10.1 or later.** That release includes "[Bugfix] GGUF: fix
> AttributeError: 'PosixPath' object has no attribute 'startswith'" (#21579) [7]. Your
> version, 0.8.5, does not have this fix. […] The fix is listed specifically for **GGUF**
> model loading [7]. If you aren't loading a GGUF model, the sources don't confirm this fix
> applies to your case. […]
>
> Sources: 8 given (3 docs pages, 3 issues, 2 releases); [7] = release notes v0.10.1, which
> is the gold source.

And for a question the corpus can't answer (issue #22182, "docs site loads slowly"):

> `INSUFFICIENT_CONTEXT: None of the sources cover how fast the vLLM documentation website
> loads, so there is no reported cause or fix for the slowdown.`

**Status:**
- **Phase 1, corpus ingestion:** done.
- **Phase 2, retrieval and its evals:** done.
- **Phase 3, the answer layer:** done. That covers the answer evals, an LLM judge,
  model-selected sources and a model audit of the labels.
- **Open:**
  - A human decision on 14 label fixes proposed after the audit.
  - A blind check of the judge by a vLLM-literate grader.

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

## Outputs (`data/corpus/`)

| File | One record per | Contents |
|---|---|---|
| `docs.jsonl` | unique (page, rendered content) | docs pages rendered at every pinned tag; `versions` lists all tags where the page is identical |
| `release_notes.jsonl` | final GitHub Release | highlights + compacted PR list ("Fix X (#123)") |
| `issues.jsonl` | resolved closed issue | question + noise-filtered thread + resolving PRs |
| `discussions.jsonl` | answered discussion (accepted answer, or maintainer reply) | question + thread, answer marked |
| `eval_candidates.jsonl` | issue/discussion created ≥ `eval.cutoff_date` | question, accepted answer, linked PRs, detected version, empty `label` block for hand-labelling |
| `manifest.json` | — | config hash, snapshot date, tag commit shas, per-file record counts + sha256, per-source filter statistics |

### Shared schema

```jsonc
{
  "id": "issue:31624",            // stable: docs:{path}@{sha12} | release:{tag} | issue:{n} | discussion:{n}
  "source_type": "issue",         // docs | release_notes | issue | discussion
  "url": "https://github.com/vllm-project/vllm/issues/31624",
  "title": "...",
  "body": "...",                  // clean markdown, ready to chunk
  "versions": ["0.30.0"],         // normalized, no "v"; see below
  "created_at": "2025-08-01T10:00:00Z",
  "updated_at": "2025-09-20T12:00:00Z",
  "author_role": "user",          // maintainer | contributor | user | bot | null
  "content_sha256": "…",          // sha256 of body
  "metadata": { … }               // source-specific, see below
}
```

Why this shape:
- **Flat and shared.** Chunking, embedding, filtering and eval code never branch on source
  type for common fields. Anything source-specific goes in `metadata`, so adding a source
  doesn't change the schema.
- **`versions` is a list** because one docs text can be valid for several releases and an
  issue can mention several. Version-aware retrieval becomes a filter (`"0.30.0" in versions`)
  rather than a separate index per version.
- **Docs dates are tag dates.** For a docs record, `created_at`/`updated_at` are the commit
  dates of the first and last pinned tag where that exact content appeared. Per-file git
  history doesn't describe a page that's assembled from snippets.
- **`author_role` instead of logins in the shared fields.** Role is what retrieval and evals
  can use ("prefer maintainer answers"). Logins stay in `metadata` for traceability.
- **JSONL, sorted by `id`, canonical JSON** (sorted keys, fixed separators). It diffs cleanly
  and gives byte-identical outputs across reruns. Converting to Parquet later is a one-liner.

`metadata` by source:
- **docs**:
  - `path`, `section`, `tags`, `includes` (snippet files resolved into the page)
  - `missing_includes`
  - `generated_reconstructed`: build-time blocks rebuilt from source (engine args)
  - `generated_omitted`: build-time blocks that couldn't be rebuilt; see Known gaps
- **release_notes**: `tag`, `prerelease_flag`, `compare_url`, `pr_refs`
- **issue**:
  - `number`, `author`, `labels`, `state_reason`, `was_stale`, `closed_at`
  - `resolution` (`maintainer_answer | merged_pr | both`), `answer_confidence`
    (`high | medium | low`, see below), `question`, `answer`
  - `linked_prs[]`: `number`, `url`, `title`, `merged_at`, `via`, `fixed_in`, `body_excerpt`
  - `closing_commit`, `detected_version`, `version_detections[]`, `fixed_in`
  - `comments_total` / `comments_kept` / `comments_dropped` (counts per drop reason)
- **discussion**: `number`, `author`, `category`, `labels`, `closed_at`, `state_reason`,
  `answer_chosen_at`, `resolution` (`accepted_answer | maintainer_reply`), `answer_confidence`,
  `question`, `answer`, `detected_version`, `version_detections`, comment counts

## How each source is built

### Docs
vLLM's docs are MkDocs (since ~v0.9; earlier releases used Sphinx and are out of scope).
For each pinned tag, `git archive` exports `docs/` from a blobless clone, plus every file the
pages include. Each page is then rendered the way the site renders it:
- **Snippets:** `pymdownx.snippets` includes (`--8<-- "path"`, `"path:section"`, line
  ranges) are resolved recursively against the same tag. There are 334 includes in v0.33
  alone, and many pull from Python source files.
- **Admonitions and tabs:** admonitions (`!!! note`, `??? code`) and content tabs (`=== "pip"`)
  become a bold label followed by the dedented body.
- **Markup cleanup:** `attr_list` braces, HTML and front matter are removed.
- **Links:** relative `.md` links become versioned docs URLs. `gh-file:`/`gh-pr:` schemes
  become GitHub URLs at the same tag. Autorefs are flattened to text.
- **Dedup:** pages are hashed with a version placeholder in their links, so identical pages
  across tags collapse into one record.

Generated sections (`api/`, `cli/`, `examples/`) and `*.inc.md` partials are excluded as
standalone pages.

**Engine arguments, rebuilt from source.** vLLM's engine-args reference (every
`vllm serve` / `LLM(...)` flag) doesn't exist in the repo as markdown. The docs build
generates it by importing vLLM. Since flags and defaults change between releases, it's one
of the most version-sensitive pages, so `engine_args.py` rebuilds it statically with `ast`
at each tag. Nothing is imported or executed:
- **Flags:** `EngineArgs.add_cli_args` in `vllm/engine/arg_utils.py` gives every flag, its
  argument group, and the config field it's bound to (`**model_kwargs["max_model_len"]`).
- **Help, types and defaults:** the config dataclasses in `vllm/config/` provide each
  field's type, default and attribute docstring. These docstrings are the same help text
  vLLM shows.
- **Choices:** `Literal[...]` aliases, including nested ones, become "possible choices".

Coverage across the pinned tags is 222–251 flags per release, all of them bound to a
resolvable config field or carrying explicit help. The per-tag numbers are in the manifest
under `engine_args_reconstruction`. The page says it was reconstructed.

### Release notes
REST `GET /repos/vllm-project/vllm/releases`, final releases only, published on or before
the snapshot. The tag format decides what counts as a pre-release: GitHub's `prerelease`
flag is unreliable here (`v0.33.0rc3` isn't flagged).

### Issues: what counts as "resolved"
A closed issue is kept if, as of the snapshot, at least one of these holds:
1. **A maintainer answered.** Maintainer means `author_association` is OWNER, MEMBER or
   COLLABORATOR, or the login is listed in `.github/CODEOWNERS` at the pinned
   `codeowners_tag`. Comments by the issue author don't count.
   - **Why:** CODEOWNERS is pinned in git, so the maintainer set is reproducible. Org
     membership drifts and can be private.
   - **Why not CONTRIBUTOR:** it only means "has one merged commit" and is far too broad.
     It's still recorded as its own role.
   - **The answer itself:** the last maintainer comment before close that has at least 40
     characters, so a trailing "Closing." doesn't shadow the real reply. Mention-only
     comments (`cc @someone`) are never answers: they route the issue, they don't answer it.
2. **A merged PR in vllm-project/vllm resolved it.** This is found via
   `closedByPullRequestsReferences` (closing keywords and "Development" links) or the
   `ClosedEvent.closer` (a PR, or a commit whose associated PR is merged).
   - **Plain timeline cross-references are not used.** They include unmerged PRs and PRs
     merged in forks: on #31624 the only "merged" cross-reference was a fork's PR #3.

`state_reason` and the bot `stale` label (on about 7.3k closed issues) are recorded but not
used to filter. Issues labelled `closed-as-slop` are dropped.

**`answer_confidence`.** "A maintainer commented" doesn't always mean "a maintainer answered".
Spot checks found triage comments ("No fixes have been proposed yet") and plans ("I am going
to open a draft PR") kept as answers. Rather than guess with brittle text rules, every record
says how much its resolution can be trusted:

| value | issues | discussions |
|---|---|---|
| `high` | a merged PR resolved it | accepted answer |
| `medium` | maintainer answer, closed as COMPLETED | maintainer reply, closed as RESOLVED |
| `low` | maintainer answer, closed as NOT_PLANNED / stale | maintainer reply, discussion still open |

Retrieval can weight or filter on it, and the eval pool carries it so labelling can start
from the high-confidence rows. Phase 2 could add an LLM judge for the `low` bucket.

`fixed_in`: each linked PR's merge commit is mapped to the first release containing it
(`git tag --contains`), which gives you "fixed in v0.30.0" for version-aware answers.

### Discussions
The original plan was "discussions with an accepted answer", but **vLLM has accepted answers
turned off in every discussion category** (`isAnswerable: false`, Q&A included). None of its
489 discussions can have one, and `discussions(answered: true)` returns 0. Discussions
therefore use two rules:
1. an accepted answer, kept so the pipeline works on repos that enable it (`high`)
2. otherwise, a maintainer reply from someone other than the asker, chosen the same way as
   for issues

New discussion activity stopped in 2025 when vLLM moved Q&A to discuss.vllm.ai. These records
help with older-version questions, but none fall inside the eval window.

### Noise filtering (`noise.py`)
- **Dropped comments:**
  - bots (`__typename == Bot`, `*[bot]`, known bot logins)
  - "+1" / "same issue" / "any update?" pings
  - "can I work on this?" claim spam. This is common on vLLM: one sampled issue had 15 of
    25 comments like that. Maintainers and comments with code or PR links are exempt.
- **Cleaned text:**
  - `collect_env.py` dumps become a one-line summary (vLLM / PyTorch / CUDA / GPUs / OS)
  - the issue-template checklist is removed
  - tracebacks keep the header, the last 3 frames and the error line, with
    `[... N frames truncated ...]` in between. vLLM's
    `(EngineCore pid=…) ERROR … [core.py:700]` log prefixes are stripped first.
  - log/CI blocks over 80 lines keep head, tail and error lines
  - HTML comments and images are removed
- Every drop is counted per reason in `metadata.comments_dropped`, and the totals are in
  the manifest.

### Version detection (`versions.py`)
Patterns, highest confidence first:
- `vLLM Version : X` from collect_env
- `vllm==X`
- `vllm/vllm-openai:vX`
- `vllm X` / `vLLM vX` in the title or body

Every candidate must resolve to a real release (from git tags up to the snapshot date), so
"vllm 3.10" never becomes a version. Dev builds
(`0.1.dev20051+g487ecf187`) are resolved through their git sha to the first release
containing that commit, or marked `git-sha-after` (low confidence) for nightlies newer than
every release. Each detection records `source`, `confidence` and `resolution`.

### API usage, caching, rate limits
- **REST:** responses are cached verbatim under `data/cache/http/` with ETags. Re-requests
  are conditional, and a `304` doesn't count against the rate limit.
- **GraphQL:** one query per page of 25 issues returns the issue, its comments, labels,
  closing PRs and closer. Fetching the same data via REST timelines would cost 3+ calls per
  issue. Each node is stored verbatim in `data/cache/graphql/{issues,discussions}/<n>.json`.
- **Incremental runs:** fetching walks `updatedAt` newest-first and stops at the watermark
  of the last *complete* crawl. Runs truncated with `--max-*` never advance the watermark.
- **Rate limits:**
  - primary limit: sleep until `x-ratelimit-reset`
  - secondary limit: honour `retry-after`, otherwise exponential backoff from 60 s
  - GraphQL `RATE_LIMITED`: handled the same way
  - expensive queries: if a GraphQL page returns 502, the page size is halved and retried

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

Plus **`labelled`**: 250 stratified real questions asked after the eval cutoff (134
answerable, 116 not). This is the held-out test set. The labels are committed in
`reference/labels.csv` and record who made each one. The current labels are model-made,
and a second-model audit checked all 250 (see Known gaps and [docs/labelling.md](docs/labelling.md)).

Metrics are record-level recall@k and MRR@10 with bootstrap 95% CIs, and comparisons between
runs are *paired* and refused unless the eval items match. A question's own issue is always
excluded from its results (leakage guard).

```bash
uv run vllm-rag eval suggest-candidates   # pooled BM25 + dense + thread-linked candidate sources
uv run vllm-rag eval apply-labels         # merge reference/labels.csv into the sheet
uv run vllm-rag eval import-labels        # validate -> data/eval/labelled.jsonl
uv run vllm-rag eval audit-sample         # seeded sample of model labels for a human check
```

**Results so far** (MRR@10, v0 → v4; details and CIs in [docs/experiments.md](docs/experiments.md))

| set | v0 hybrid, mixed | best setup now (v4) |
|---|---|---|
| labelled (250 real held-out questions; 134 answerable) | 0.196 | 0.491 (BM25, per-source + version filter) |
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
uv run vllm-rag ask "..." --config config/experiments/answer_claude_select.yaml  # recommended: Claude + source selection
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
| ANS-1 baseline (versioned prompt, 8 sources) | 0.55 | 0.22 | 0.16 | 0.49 | 0.31 | 0.38 | 0.29 | — |
| ANS-2 no version info in prompt | 0.50 | 0.52 | 0.52 | 0.49 | 0.18 | 0.18 | 0.16 | rejected |
| ANS-3 one version per docs page | 0.54 | 0.21 | 0.18 | 0.52 | 0.28 | 0.41 | 0.26 | adopted (default) |
| ANS-4 13 sources | 0.58 | 0.26 | 0.14 | 0.57 | 0.26 | 0.38 | 0.29 | rejected |
| ANS-5 stricter abstention rule | 0.53 | 0.30 | 0.27 | 0.49 | 0.28 | 0.39 | 0.25 | rejected |
| ANS-6 Claude Opus 5.5 as the answerer | 0.65 | 0.78 | 0.47 | 0.52 | 0.42 | 0.45 | 0.37 | measured |
| ANS-7 4B + LLM-selected sources | 0.58 | 0.18 | 0.08 | 0.63 | 0.37 | 0.46 | 0.31 | reported (needs API) |
| ANS-8b control: ANS-6 with every item filled to 8 sources | 0.65 | 0.78 | 0.46 | 0.52 | 0.42 | 0.45 | 0.38 | control |
| ANS-8 Opus + LLM-selected sources | 0.70 | 0.71 | 0.31 | 0.63 | 0.53 | 0.59 | 0.49 | adopted for Claude |
| ANS-10 ANS-8 + release shown as top-3 bullets | 0.71 | 0.72 | 0.29 | 0.63 | 0.57 | 0.62 | 0.54 | not adopted (judge CI touches 0) |

What this says so far:
- **Version metadata in the prompt** is what makes answers name the right release (0.38 vs 0.18).
- **The 4B model can't tell answerable from unanswerable questions.** Its abstention accuracy
  stays near 0.55 whatever the prompt says; prompts only move how often it declines.
- **Claude can tell them apart.** With the same sources, Opus declines 78% of unanswerable
  questions (4B: 21%). When it does answer, the judge scores it 0.70 (4B: 0.32). Its citations
  are all valid, and it cites a gold source 80% of the time when one was retrieved (4B: 54%).
- **Retrieval is now the ceiling.** When no gold source was retrieved, both models score
  about 0.1 on the judge (4B 0.11, Opus 0.08), and Opus mostly declines instead of
  guessing. When one was retrieved, Opus scores 0.64 and the 4B model 0.41. Gold is in
  context for only 52% of answerable questions, so better retrieval is the next lever.
- **Source selection raises that ceiling.** A model picking the 8 sources from about 40
  candidates puts gold in context for 63%. Opus turns that into a judge score of 0.49
  (from 0.37); the 4B model gains little (0.26 → 0.31, n.s.).
- **The judge score is not human-validated.** It comes from `claude-sonnet-5-5`, a different
  model from the Opus answerer. The planned blind check against human grades was replaced
  by a non-expert review of the judge's verdicts on 30 answers. The reviewer changed none of
  26 pre-filled verdicts; on 4 blind grades they matched the judge on 1, and the other 3 were
  partial-vs-incorrect near misses. Read it as an LLM-judged score; the deviation is recorded in
  [docs/experiments.md](docs/experiments.md#answer-correctness-the-llm-judge-rules-fixed-before-any-judge-output).

## Known gaps
- **`fixed_in` misses one kind of cherry-pick.** Patch-release cherry-picks are matched by
  the PR number in the commit subject (v4). The one known miss is #38083 in v0.18.1, which
  was folded into commits with no PR number.
- **The `labelled` set is model-labelled** (silver labels; `labelled_by` per row). A second
  Claude model audited all 250 and agrees with 97% of the answerable calls, 91% of the gold
  sources and 90% of the scored gold answers. It flagged 18 labels. I checked each against
  the corpus: 4 flags were the auditor's errors, and 14 fixes are proposed in
  `reference/label_fix_proposals.json`, pending a human decision (`eval revise-labels`, then
  `scripts/rescore_after_relabel.sh`). Applying all 14 in a scratch copy moves every headline
  number by at most 0.015, and no conclusion changes (`scripts/label_sensitivity.sh`). No
  vLLM-literate human has audited the labels yet; see [docs/labelling.md](docs/labelling.md).
- **The judge is spot-checked, not validated.** The planned blind human calibration
  (Cohen's κ ≥ 0.6) wasn't possible without a vLLM-literate grader. A non-expert reviewed the
  judge's verdicts on 30 answers and changed none. Treat judge scores as LLM-judged.
- **Other build-time generated docs content** (metrics tables, attention-backend priority
  tables) still needs vLLM imported to produce. These blocks appear as
  `_[Build-time generated content omitted: …]_` and are listed in
  `metadata.generated_omitted`. Engine args *are* rebuilt; see above.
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
src/vllm_rag/llm/            LLM backends (MLX, Claude), response cache, export/import, spend cap
src/vllm_rag/evals/          eval-set derivation, label sheet round trip, metrics + bootstrap,
                             runner, paired compare, answer evals
  judge.py                   LLM judge, blind grading sheet, Cohen's kappa
  audit_llm.py               model audit of the labels
config/rag.yaml              Phase 2/3 config (pinned models, chunk sizes, retrieval, answers)
config/experiments/          one small YAML diff per experiment (inherits rag.yaml)
docs/experiments.md          experiment log: hypothesis, change, paired result, decision
docs/labelling.md            labelling guide, provenance, and the label audits
reference/                   committed manifests, eval/answer/audit summaries, model responses,
                             proposed label fixes
scripts/reproduce.sh         one command: corpus -> index -> evals -> answers -> judge -> audit -> verify
scripts/claude_runs.sh       the paid Claude steps, with the API key entered at a hidden prompt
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
