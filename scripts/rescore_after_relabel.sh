#!/usr/bin/env bash
# After label fixes (eval revise-labels): rebuild labelled.jsonl and re-score every answer run.
# Answers replay from the cache (the prompts don't depend on labels); the judge re-runs, which
# calls the API only for items whose gold answer changed. Then refresh the references.
# Usage: bash scripts/rescore_after_relabel.sh run:config ...  (as in reproduce.sh; pass all
# nine answer runs so every reference summary is refreshed)
set -euo pipefail
uv run vllm-rag eval export-labels
uv run vllm-rag eval import-labels
names=()
for run in "$@"; do
  name=${run%%:*}
  uv run vllm-rag eval answers --name "$name" --config "config/${run#*:}.yaml" --offline-llm > /dev/null
  uv run vllm-rag eval judge "$name" --config "config/${run#*:}.yaml" > /dev/null
  cp "data/eval/answers/$name/summary.json" "reference/answers/${name}_summary.json"
  names+=("$name")
done
# export every run with a reference summary, not only the re-scored ones, so the committed
# responses still cover all of reproduce.sh
all_runs=()
for f in reference/answers/*_summary.json; do all_runs+=("$(basename "$f" _summary.json)"); done
uv run vllm-rag eval export-llm-cache "${all_runs[@]}"
