"""vLLM version detection in issue/discussion text.

Patterns, in priority order:
  high    `vLLM Version : X` from the bug template's collect_env.py output
  high    `vllm==X` (pip pin) and `vllm/vllm-openai:vX` (Docker image tag)
  medium  `vllm X` / `vLLM vX` / `vllm version: X` in the title or body
Every candidate is validated against the set of real release versions (from git tags up to
the snapshot date), so "vllm 3.10" or a random number never becomes a version.

Dev builds (`0.1.dev20051+g487ecf187`, `0.11.1rc2.dev45+gabc1234`) carry a git sha. When
the sha is in the repo we map it to the first release containing that commit; a nightly
newer than every release maps to the latest release it was built after (low confidence).
"""

from __future__ import annotations

import re
from collections.abc import Callable
from dataclasses import asdict, dataclass

_FINAL = re.compile(r"^v?\d+\.\d+\.\d+(?:\.\d+)?(?:\.post\d+)?$")
_VER = r"\d+\.\d+(?:\.\d+){0,2}(?:(?:rc|a|b)\d+)?(?:\.post\d+)?(?:\.dev\d+)?(?:\+[0-9A-Za-z.]+)?"
_PARSE = re.compile(
    r"^v?(?P<rel>\d+\.\d+(?:\.\d+){0,2})(?P<pre>(?:rc|a|b)\d+)?(?P<post>\.post\d+)?"
    r"(?:\.dev(?P<dev>\d+))?(?:\+(?P<local>[0-9A-Za-z.]+))?$"
)
_SHA_IN_LOCAL = re.compile(r"(?:^|\.)g([0-9a-f]{7,40})(?:\.|$)")

PATTERNS: list[tuple[str, str, re.Pattern[str]]] = [
    ("collect_env", "high", re.compile(rf"(?m)^\s*vLLM Version\s*:\s*v?({_VER})")),
    ("pip_pin", "high", re.compile(rf"(?i)\bvllm\s*==\s*v?({_VER})")),
    ("docker_tag", "high", re.compile(rf"(?i)\bvllm/vllm-openai(?:-rocm|-cpu)?:v?({_VER})")),
    (
        "text",
        "medium",
        re.compile(
            rf"(?i)(?<![/\w-])vllm(?:[ \t]+version)?[ \t]*(?:[:=][ \t]*)?(?:[ \t]v|v|[ \t]|-)({_VER})\b"
        ),
    ),
]
_CONF_RANK = {"high": 0, "medium": 1, "low": 2}


def is_final_release(tag: str) -> bool:
    return bool(_FINAL.match(tag))


def normalize_tag(tag: str) -> str:
    return tag[1:] if tag.startswith("v") else tag


def version_key(v: str) -> tuple[int, ...]:
    nums = re.findall(r"\d+", v.split("+")[0])
    return tuple(int(n) for n in nums)


@dataclass(frozen=True)
class Detection:
    version: str
    raw: str
    source: str
    confidence: str
    resolution: str  # exact | prerelease-base | minor-only | git-sha-contained | git-sha-after

    def to_dict(self) -> dict[str, str]:
        return asdict(self)


ShaResolver = Callable[[str], tuple[str | None, str]]


class VersionDetector:
    def __init__(self, known_releases: set[str], sha_resolver: ShaResolver | None = None) -> None:
        self.known = known_releases
        self.sha_resolver = sha_resolver

    def resolve(self, raw: str) -> tuple[str | None, str, str | None]:
        """Map a raw version string to a known release. Returns (version, resolution, conf_cap)."""
        m = _PARSE.match(raw.strip())
        if not m:
            return None, "unparsed", None
        rel, pre, post, dev, local = (m.group(k) for k in ("rel", "pre", "post", "dev", "local"))
        if local and self.sha_resolver:
            sha_m = _SHA_IN_LOCAL.search(local)
            if sha_m:
                ver, how = self.sha_resolver(sha_m.group(1))
                if ver:
                    return ver, f"git-sha-{how}", "low" if how == "after" else None
        if post and f"{rel}{post}" in self.known:
            return f"{rel}{post}", "exact", None
        if rel in self.known:
            # A dev/rc build of X is a pre-release of X (PEP 440 ordering).
            return rel, "prerelease-base" if (pre or dev) else "exact", None
        if rel.count(".") == 1 and f"{rel}.0" in self.known and not (pre or dev):
            return f"{rel}.0", "minor-only", "low"
        return None, "not-a-release", None

    def detect(self, *texts: str | None) -> list[Detection]:
        found: list[tuple[int, tuple[int, int], Detection]] = []
        for text_idx, text in enumerate(texts):
            if not text:
                continue
            for source, conf, pat in PATTERNS:
                for m in pat.finditer(text):
                    raw = m.group(1).rstrip(".")
                    version, resolution, cap = self.resolve(raw)
                    if version is None:
                        continue
                    final_conf = cap if cap and _CONF_RANK[cap] > _CONF_RANK[conf] else conf
                    det = Detection(version, raw, source, final_conf, resolution)
                    found.append((_CONF_RANK[final_conf], (text_idx, m.start()), det))
        found.sort(key=lambda t: (t[0], t[1]))
        seen: set[str] = set()
        result = []
        for _, _, det in found:
            if det.version not in seen:
                seen.add(det.version)
                result.append(det)
        return result
