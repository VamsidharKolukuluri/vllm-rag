#!/usr/bin/env bash
# The paid Claude steps: the LLM judge on the answer runs, then the Claude answer experiment.
# The API key is asked for with a hidden prompt and lives only in this process's environment:
# it is never written to disk, shell history, or the LLM cache (which stores responses only).
# Run from the project root in your own terminal: bash scripts/claude_runs.sh
set -euo pipefail

read -rsp "Anthropic API key (input hidden): " ANTHROPIC_API_KEY
echo
export ANTHROPIC_API_KEY
trap 'unset ANTHROPIC_API_KEY' EXIT

# one-question smoke test, so a bad key fails before the long runs
uv run vllm-rag eval answers --name smoke_claude --config config/experiments/answer_claude.yaml --limit 1
rm -rf data/eval/answers/smoke_claude

for run in ans_dedupe ans_base ans_naive ans_wide ans_strict; do
  uv run vllm-rag eval judge "$run"
done

uv run vllm-rag eval answers --name ans_claude --config config/experiments/answer_claude.yaml
uv run vllm-rag eval judge ans_claude

echo "Done. Everything is cached; later runs replay with --offline-llm and need no key."
