"""Shared record schema for every corpus source, plus deterministic JSONL I/O.

Every source (docs, release notes, issues, discussions) is normalized to the same flat
`Record`, so downstream phases (chunking, embedding, filtering, evals) never branch on
source type for the common fields. Anything source-specific lives in `metadata`.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Iterable
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, field_validator

SourceType = Literal["docs", "release_notes", "issue", "discussion"]
AuthorRole = Literal["maintainer", "contributor", "user", "bot"]


class Record(BaseModel):
    id: str
    source_type: SourceType
    url: str
    title: str
    body: str
    # Normalized versions without the leading "v" (e.g. "0.31.0"). For docs: every pinned
    # tag whose rendered page is byte-identical. For release notes: the release. For
    # issues/discussions: detected versions, primary (highest-confidence) first.
    versions: list[str]
    created_at: str
    updated_at: str
    author_role: AuthorRole | None
    content_sha256: str
    metadata: dict[str, Any]

    @field_validator("created_at", "updated_at")
    @classmethod
    def _utc_iso(cls, v: str) -> str:
        return to_iso(parse_dt(v))


def parse_dt(value: str | datetime) -> datetime:
    if isinstance(value, datetime):
        dt = value
    else:
        dt = datetime.fromisoformat(value.replace("Z", "+00:00"))
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=UTC)
    return dt.astimezone(UTC)


def to_iso(dt: datetime) -> str:
    return dt.astimezone(UTC).strftime("%Y-%m-%dT%H:%M:%SZ")


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def dumps(obj: Any) -> str:
    """Canonical JSON: sorted keys, no whitespace variance, UTF-8 preserved."""
    return json.dumps(obj, sort_keys=True, ensure_ascii=False, separators=(",", ":"))


def write_jsonl(path: Path, rows: Iterable[dict[str, Any]], sort_key: str = "id") -> int:
    """Write rows sorted by `sort_key` so reruns over the same inputs are byte-identical."""
    rows = sorted(rows, key=lambda r: r[sort_key])
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with tmp.open("w", encoding="utf-8", newline="\n") as f:
        for row in rows:
            f.write(dumps(row) + "\n")
    tmp.replace(path)
    return len(rows)


def write_records(path: Path, records: Iterable[Record]) -> int:
    return write_jsonl(path, (r.model_dump() for r in records))


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    with path.open(encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]
