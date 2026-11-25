#!/usr/bin/env bash
# One command from a fresh clone to verified numbers:
#   corpus -> index -> eval sets -> eval run -> check against reference/v4_summary.json
#   -> answer evals replayed from reference/llm_responses.jsonl.gz -> check against reference/answers/
#
#   GITHUB_TOKEN=... scripts/reproduce.sh          # full build (~1h API paging + ~15 min embedding)
#   OFFLINE=1 scripts/reproduce.sh                 # rebuild from an existing data/cache, no network
#
# Run name: repro (data/eval/results/repro/). Exits non-zero if any metric mean differs from
# the reference by more than 0.01 (exact on the same hardware; see `vllm-rag eval verify --help`).
set -euo pipefail
cd "$(dirname "$0")/.."

# Exit non-zero unless two JSON files are equal. (A `check && echo` list doesn't stop `set -e`.)
same_json() {
  if ! python3 -c 'import json,sys; a,b=(json.load(open(p)) for p in sys.argv[1:3]); sys.exit(a!=b)' "$1" "$2"; then
    echo "MISMATCH: $1 differs from $2" >&2
    exit 1
  fi
  echo "$3"
}

uv sync --frozen --inexact   # --inexact: keep optional extras (claude, local) already installed
if [[ "${OFFLINE:-0}" == "1" ]]; then
  uv run vllm-rag ingest --offline all
else
  : "${GITHUB_TOKEN:?set GITHUB_TOKEN (public read access is enough), or OFFLINE=1 with an existing cache}"
  uv run vllm-rag ingest all
fi

# corpus identity: record counts and hashes vs the reference manifest (informational)
uv run python - <<'PY'
import json
ref = json.load(open("reference/corpus_manifest.json"))
got = json.load(open("data/corpus/manifest.json"))
for name, f in ref["files"].items():
    g = got["files"].get(name, {})
    same = g.get("sha256") == f["sha256"]
    print(f"{name:24s} records {g.get('records')!s:>6} (ref {f['records']:>6})  {'identical' if same else 'DIFFERS'}")
PY

uv run vllm-rag index build
uv run vllm-rag eval build-sets
if [[ -f reference/labels.csv ]]; then  # committed labels -> data/eval/labelled.jsonl
  # the sheet rows for exactly the labelled ids (re-sampling can pick other questions)
  uv run vllm-rag eval sheet-from-labels reference/labels.csv
  uv run vllm-rag eval apply-labels reference/labels.csv
  uv run vllm-rag eval import-labels
fi
uv run vllm-rag eval run --name repro > /dev/null
uv run vllm-rag eval verify repro

# Phase 3 answers: replay the committed model responses (no model, no API key) and check the
# answer metrics exactly. A prompt that differs from the reference run (e.g. a different corpus)
# is a cache miss and fails loudly instead of calling a model.
uv run vllm-rag eval import-llm-cache reference/llm_responses.jsonl.gz
for run in ans_base:experiments/answer_base ans_naive:experiments/answer_naive ans_dedupe:rag \
           ans_wide:experiments/answer_wide ans_strict:experiments/answer_strict \
           ans_claude:experiments/answer_claude ans_claude_select:experiments/answer_claude_select \
           ans_select:experiments/answer_select ans_claude_bullets:experiments/answer_claude_bullets \
           ans_claude_fill:experiments/answer_claude_fill; do
  name=${run%%:*}
  uv run vllm-rag eval answers --name "repro_$name" --config "config/${run#*:}.yaml" --offline-llm > /dev/null
  uv run vllm-rag eval judge "repro_$name" --offline-llm > /dev/null   # judge verdicts replay too
  uv run vllm-rag eval verify-answers "repro_$name" --reference "reference/answers/${name}_summary.json"
done

# Model audit of the labels (a second model checks a seeded sample; not the human audit):
# rebuild the sample, replay the auditor's responses, and compare the agreement rates. The
# audits ran on the labels before the 2026-11-14 fixes, so they are rebuilt from those.
[ -f data/eval/audit_sheet.csv ] ||
  uv run vllm-rag eval audit-sample --n 30 --before reference/labels_before_fixes.csv > /dev/null
uv run vllm-rag eval audit-llm --offline-llm > /dev/null
same_json data/eval/audit_llm_result.json reference/audit_llm_result.json "label audit: matches reference"
uv run vllm-rag eval audit-llm --full --before reference/labels_before_fixes.csv --offline-llm > /dev/null
same_json data/eval/audit_llm_full_result.json reference/audit_llm_full_result.json "full label audit: matches reference"

# Blind model adjudication of the proposed label fixes (Opus picks between the current and the
# proposed labelling, shown as A/B in a seeded order): replay and compare.
uv run vllm-rag eval adjudicate-fixes --offline-llm > /dev/null
same_json data/eval/label_fix_adjudication_result.json reference/label_fix_adjudication_result.json "label-fix adjudication: matches reference"

# ANS-9 stage 1 (query rewrite, retrieval only): replay the rewrites and compare.
uv run vllm-rag eval rewrite-retrieval --offline-llm > /dev/null
same_json data/eval/rewrite_retrieval_result.json reference/rewrite_retrieval_result.json "ANS-9 stage 1: matches reference"

# ANS-10b: ANS-8 vs ANS-10 on a fresh 250-question set (data/eval_fresh/), drawn from the eval
# candidates not in the first set and labelled before any answer ran. Replay and check exactly.
F=config/experiments/fresh_rag.yaml
uv run vllm-rag eval sheet-from-labels reference/labels_fresh.csv --config "$F" > /dev/null
uv run vllm-rag eval apply-labels reference/labels_fresh.csv --config "$F" > /dev/null
uv run vllm-rag eval import-labels --config "$F" > /dev/null
uv run vllm-rag eval import-llm-cache reference/llm_responses_fresh.jsonl.gz > /dev/null
for name in fresh_claude_select fresh_claude_bullets; do
  uv run vllm-rag eval answers --name "repro_$name" --config "config/experiments/$name.yaml" --offline-llm > /dev/null
  uv run vllm-rag eval judge "repro_$name" --config "config/experiments/$name.yaml" --offline-llm > /dev/null
  uv run vllm-rag eval verify-answers "repro_$name" --config "$F" \
    --reference "reference/answers_fresh/${name}_summary.json"
done
# Model audit of the fresh labels (same auditor and rubric as the first set): replay and compare.
uv run vllm-rag eval audit-llm --full --config "$F" --offline-llm > /dev/null
same_json data/eval_fresh/audit_llm_full_result.json reference/audit_llm_fresh_result.json "fresh-set label audit: matches reference"
