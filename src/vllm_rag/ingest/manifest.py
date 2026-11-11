"""manifest.json: what was built, from what, with counts and content hashes.

Deliberately contains no wall-clock timestamps or request counters, so two builds from the
same cache + config produce a byte-identical manifest (and `diff` is a reproducibility test).
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

from .. import __version__
from .config import CorpusConfig
from .schema import to_iso

OUTPUT_FILES = ["docs", "release_notes", "issues", "discussions", "eval_candidates"]


def file_entry(path: Path) -> dict[str, Any]:
    data = path.read_bytes()
    return {
        "path": path.name,
        "records": data.count(b"\n"),
        "bytes": len(data),
        "sha256": hashlib.sha256(data).hexdigest(),
    }


def update_manifest(out_dir: Path, cfg: CorpusConfig, source: str, info: dict[str, Any]) -> Path:
    """Record `info` for `source` and refresh hashes of every output file present."""
    path = out_dir / "manifest.json"
    manifest = json.loads(path.read_text()) if path.exists() else {}
    sources = manifest.get("sources", {})
    sources[source] = info
    manifest = {
        "tool": {"name": "vllm-rag", "version": __version__},
        "repo": cfg.repo,
        "snapshot_date": to_iso(cfg.snapshot_date),
        "config_sha256": cfg.config_sha256,
        "eval_cutoff_date": to_iso(cfg.eval.cutoff_date),
        "files": {
            name: file_entry(out_dir / f"{name}.jsonl")
            for name in OUTPUT_FILES
            if (out_dir / f"{name}.jsonl").exists()
        },
        "sources": dict(sorted(sources.items())),
    }
    out_dir.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n")
    return path
