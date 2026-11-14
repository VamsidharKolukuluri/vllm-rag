# Phase 3 plan: the answer layer

**Status (2026-11-13): Phase 3 is complete.** Option C is built: one LLM interface with a
local MLX backend (Qwen3-4B, pinned) and a Claude backend.
- **All five steps are done.** Steps 1–3 cover the interface and cache, the answer evals plus
  an LLM judge, and the version-aware rules. Step 4 has ten experiments
  (ANS-1..10), a control (ANS-8b) and a fresh-set re-test (ANS-10b), all in
  `docs/experiments.md`. Step 5 is the README summary with a recorded example.
- **The recommended setup is Opus 5.5 with LLM source selection and release notes shown as
  their best-matching bullets** (ANS-8 + ANS-10, adopted after the fresh-set re-test ANS-10b).
- **Two things are open, both needing a human:**
  - a check of the 8 label fixes applied after a blind model adjudication;
  - a blind judge check by a vLLM-literate grader.

The rest of this file is the original proposal.

**Goal:** turn retrieval into cited, version-aware answers, and measure answer quality as
rigorously as retrieval: paired comparisons with CIs, a held-out set, and every number
reproducible.

## What gets built

1. **`vllm-rag ask "…" [--version 0.30.0]`**
   - **Retrieval:** v2, the current default. Separate lists for docs (version-filtered),
     threads and release notes, merged into a context budget of about 3k tokens.
   - **Prompt:** numbered sources. Each source carries its type, title, URL and the versions
     it applies to.
   - **Answer:** claims cite sources (`[2]`). The model states the version it answers for, and
     declines ("not in the docs/issues I have") when the sources don't support an answer.
2. **Version awareness**
   - Detect the user's version from the question (the Phase 1 detector) or `--version`.
   - Keep a fix whose release is newer than the user's version: it is the answer ("fixed in
     v0.10.1, upgrade").
   - Drop docs from other versions.
3. **Answer evals** (`vllm-rag eval answers`), run on the labelled set:

   | metric | how | needs |
   |---|---|---|
   | citation validity | every `[n]` exists, and the cited chunk supports the sentence (LLM judge, entailment prompt) | — |
   | correctness vs `gold_answer` | LLM judge, 3-point scale, rubric fixed in advance, prompts and outputs cached | your `gold_answer` labels |
   | abstention | precision and recall of "can't answer" against `answerable_y_n` = n | your labels |
   | version correctness | the answer's stated version or fix release matches `applies_to_versions` / `fixed_in` | your labels |
   | retrieval → answer | answer metrics grouped by whether gold was retrieved, which separates retrieval failures from generation failures | — |

   - **Calibrating the judge:** I hand-check the judge on 30 items and report agreement
     (Cohen's κ) before trusting it. If agreement is poor, the metric is dropped rather than
     reported.
4. **Reproducibility:** all LLM calls go through a cache keyed by (model id, prompt sha,
   params), stored in `data/llm_cache/`, so `eval answers` re-runs offline and
   byte-identically. Model IDs are pinned in `config/rag.yaml`.
5. **Experiments in the existing format**, examples:
   - context budget (1.5k vs 3k vs 6k tokens)
   - the docs-first vs interleaved source ordering
   - an LLM reranker, which revisits EXP-4 now that a strong model is in the loop
   - query routing (EXP-5 follow-up), decided on labelled real questions

## Decision needed from you: which LLM

| option | quality | cost | reproducibility | notes |
|---|---|---|---|---|
| **A. Claude API** (e.g. `claude-sonnet-5-5` to answer, `claude-haiku-5-5` to judge) | highest | pay per call; small at a few hundred eval items, plus the cache | cached responses committed as eval artifacts; re-running live can differ | needs an `ANTHROPIC_API_KEY` |
| **B. Local open model** (e.g. a 7–8B instruct model, 4-bit, via llama.cpp / MLX on the M3 Pro) | clearly weaker on long, noisy contexts | free | fully local; seeded, greedy decoding | about 5–10 GB download; slow on 18 GB RAM, roughly 10–20 s per answer |
| **C. Both** behind one interface: A as the default, B as a "fully offline" config | — | — | — | adds a little interface code; the comparison itself is an interesting experiment |

**My recommendation: C, with A as the default.** Answer quality is what a reviewer will try
first, and the cache keeps the numbers reproducible without a key. B keeps the "runs offline
on a laptop" story, and comparing A and B is itself a result. If you'd rather avoid an API
key, B alone works; expect weaker answers.

## Order of work (each step ends with tests and an experiment-log entry)

1. LLM client interface, response cache, and `ask` (the answer prompt, citation parsing)
2. answer-eval harness and judge calibration; first numbers on the labelled rows
3. the version-aware answer rules, with a paired comparison against the naive prompt
4. experiments (context budget, LLM reranker, routing)
5. README "try it" section, with example Q&A transcripts

## What I need from you

1. Choose A, B or C. For A or C, add `ANTHROPIC_API_KEY` to `.env` (gitignored, like
   `GITHUB_TOKEN`).
2. Label at least ~100 rows of `data/eval/label_sheet.csv` (guide: `docs/labelling.md`).
   The answer evals need `gold_answer` and `answerable_y_n`. Steps 1 and 3 don't need labels,
   so they can start before you finish.
