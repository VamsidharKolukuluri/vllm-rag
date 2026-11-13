#!/usr/bin/env bash
# Label sensitivity check: apply every proposed label fix (reference/label_fix_proposals.json)
# in a scratch copy of data/eval, re-score the three headline runs offline, and print the
# metrics next to the official ones. The official labels are not touched.
set -euo pipefail
S=$(mktemp -d)
mkdir -p "$S/eval"
rsync -a --exclude answers --exclude results data/eval/ "$S/eval/"
python3 -c 'import json,sys; d=json.load(open("reference/label_fix_proposals.json")); json.dump({p["id"]:"apply" for p in d if p["kind"]!="keep"}, open(sys.argv[1],"w"))' "$S/decisions.json"
for c in rag experiments/answer_claude experiments/answer_claude_select; do
  printf 'base: %s/config/%s.yaml\neval_dir: %s/eval\n' "$PWD" "$c" "$S" > "$S/$(basename "$c").yaml"
done
uv run vllm-rag eval import-llm-cache reference/llm_responses.jsonl.gz > /dev/null
uv run vllm-rag eval import-llm-cache reference/llm_responses_sensitivity.jsonl.gz > /dev/null
uv run vllm-rag eval revise-labels "$S/decisions.json" --reviewer "sensitivity check" --config "$S/rag.yaml" > /dev/null
uv run vllm-rag eval import-labels --config "$S/rag.yaml" > /dev/null
for n in ans_dedupe:rag ans_claude:answer_claude ans_claude_select:answer_claude_select; do
  name=${n%%:*}; cfg="$S/${n#*:}.yaml"
  uv run vllm-rag eval answers --name "$name" --config "$cfg" --offline-llm > /dev/null
  uv run vllm-rag eval judge "$name" --config "$cfg" --offline-llm > /dev/null
  python3 - "$name" "$S" <<'PY'
import json, sys
n, s = sys.argv[1:]
a = json.load(open(f"reference/answers/{n}_summary.json"))["results"]
b = json.load(open(f"{s}/eval/answers/{n}/summary.json"))["results"]
print(n, {k: f"{a[k]['mean']:.3f} -> {b[k]['mean']:.3f}" for k in ("gold_in_context", "judge_score", "abstain_correct")})
PY
done
