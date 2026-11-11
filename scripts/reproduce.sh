#!/usr/bin/env bash
# One command from a fresh clone to verified numbers:
#   corpus -> index -> eval sets -> eval run -> check against reference/v4_summary.json
#
#   GITHUB_TOKEN=... scripts/reproduce.sh          # full build (~1h API paging + ~15 min embedding)
#   OFFLINE=1 scripts/reproduce.sh                 # rebuild from an existing data/cache, no network
#
# Run name: repro (data/eval/results/repro/). Exits non-zero if any metric mean differs from
# the reference by more than 0.01 (exact on the same hardware; see `vllm-rag eval verify --help`).
set -euo pipefail
cd "$(dirname "$0")/.."

uv sync --frozen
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
  uv run vllm-rag eval apply-labels reference/labels.csv
  uv run vllm-rag eval import-labels
fi
uv run vllm-rag eval run --name repro > /dev/null
uv run vllm-rag eval verify repro
