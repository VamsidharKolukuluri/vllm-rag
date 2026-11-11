"""Noise filtering for GitHub issue/discussion text.

Two layers:
- comment-level: drop bot comments, "+1"/"any update?" pings and "can I work on this?"
  claim spam (common on vLLM issues: one sampled issue had 15 of 25 comments like that).
- text-level (`clean_markdown`): collapse `collect_env.py` dumps into a one-line summary,
  remove the issue-template checklist, truncate tracebacks to the last frames + the error
  line, and head/tail-truncate long log/CI dumps while keeping error lines.
"""

from __future__ import annotations

import re
from collections import Counter
from dataclasses import dataclass

# ----------------------------------------------------------------------------- bots

KNOWN_BOTS = {
    "github-actions",
    "mergify",
    "dependabot",
    "codecov",
    "pre-commit-ci",
    "coderabbitai",
    "gemini-code-assist",
    "copilot-pull-request-reviewer",
    "sourcery-ai",
    "dosubot",
    "stale",
}


def is_bot(author: dict | None) -> bool:
    if not author:
        return False  # deleted ("ghost") users are not bots
    login = (author.get("login") or "").lower()
    return (
        author.get("__typename") == "Bot"
        or author.get("type") == "Bot"
        or login.endswith("[bot]")
        or login in KNOWN_BOTS
    )


# --------------------------------------------------------------- comment-level

# Each clause of a comment must match this vocabulary for it to count as a ping/+1.
_PING_CLAUSE = re.compile(
    r"^(?:"
    r"\+\d+|👍+|bump|up|ping|following|subscribed?|"
    r"same(?: here| issue| problem| error| bug| for me| question)?(?: here)?|"
    r"me too|me as well|i have the same (?:issue|problem|error|question)|"
    r"(?:i'?m |we'?re )?(?:also )?(?:seeing|having|facing|hitting) (?:this|the same)(?: issue| problem| error)?(?: too| as well)?|"
    r"any (?:updates?|progress|news|eta|solutions?|fix)(?: on this)?|"
    r"(?:is there )?any update(?:s)?(?: on this)?|"
    r"thanks?(?: you)?(?: so much| a lot)?|thank you(?: so much| very much)?|thx|ty|"
    r"great|nice|cool|awesome|ok|okay|got it"
    r")$"
)

_CLAIM = re.compile(
    r"\b(?:can|could|may) i (?:please )?(?:be assigned|get assigned|work on|take|pick|have a go)\b"
    r"|\b(?:i'?d|i would) (?:like|love) to (?:work on|take|pick|tackle|fix|contribute|help|look)\b"
    r"|\b(?:i want to|i'?ll|i will|i can|let me) (?:work on|take (?:this|it|a look)|pick (?:this|it) up|tackle)\b"
    r"|\bplease assign\b|\bassign (?:this|it) to me\b"
    r"|\bis (?:this|the) issue (?:still )?open\b|\bis this still (?:open|available|needed)\b"
    r"|\bis (?:anyone|someone) (?:still )?working on\b",
    re.IGNORECASE,
)
_REF = re.compile(r"(?:#\d{2,}|https?://)")
_MENTION_PREFIX = re.compile(r"^(?:@[\w-]+[\s,:]*)+")


def _strip_quotes(text: str) -> str:
    return "\n".join(line for line in text.splitlines() if not line.lstrip().startswith(">"))


def noise_reason(text: str | None, role: str | None, claim_max_chars: int = 400) -> str | None:
    """Return why a comment is noise (`empty`, `ping`, `claim`), or None to keep it."""
    body = _strip_quotes(strip_html_comments(text or "")).strip()
    if not body:
        return "empty"
    norm = _MENTION_PREFIX.sub("", body.lower()).strip()
    clauses = [c.strip() for c in re.split(r"[,.!?;。\n]+|\s+-\s+", norm) if c.strip()]
    if len(norm) <= 120 and clauses and all(_PING_CLAUSE.match(c) for c in clauses):
        return "ping"
    # Maintainers saying "I'll fix this" are signal, not spam; so are comments that point
    # at a PR/issue/link or include code.
    if (
        role != "maintainer"
        and len(body) <= claim_max_chars
        and "```" not in body
        and not _REF.search(body)
        and _CLAIM.search(body)
    ):
        return "claim"
    return None


# ------------------------------------------------------------------ text-level

_HTML_COMMENT = re.compile(r"<!--.*?-->", re.DOTALL)
_DETAILS = re.compile(r"<details[^>]*>(.*?)</details>", re.DOTALL | re.IGNORECASE)
_SUMMARY = re.compile(r"<summary[^>]*>(.*?)</summary>", re.DOTALL | re.IGNORECASE)
_IMG_MD = re.compile(r"!\[[^\]]*\]\([^)]*\)")
_IMG_HTML = re.compile(r"<img\b[^>]*>", re.IGNORECASE)
_TAG = re.compile(r"</?(?:details|summary|p|br|div|span|sub|sup|b|i|code)\b[^>]*>", re.IGNORECASE)
_CHECKLIST_HEADING = re.compile(r"^#{1,6}\s*Before submitting a new issue", re.IGNORECASE)
_ENV_MARKERS = ("Collecting environment information", "collect_env", "PyTorch version")

TB_HEADER = re.compile(r"^\s*Traceback \(most recent call last\):\s*$")
_FRAME = re.compile(r'^\s*File "[^"]*", line \d+')
_CARETS = re.compile(r"^\s*[\^~]+\s*$")
# vLLM log prefixes, e.g. "(EngineCore_DP0 pid=123) ERROR 10-31 12:00:00 [core.py:700] "
_LOG_PREFIX = re.compile(
    r"^(?:\((?:[\w-]+) pid=\d+\)\s*)?"
    r"(?:(?:INFO|DEBUG|WARNING|WARN|ERROR|CRITICAL)\s+\d{2}-\d{2} \d{2}:\d{2}:\d{2}(?:\.\d+)?\s+\[[^\]]*\]\s?)?"
)
_ERRORISH = re.compile(r"\b(?:ERROR|Error|error:|Exception|FAILED|Failed|RuntimeError|CUDA error|OOM)\b")
_FENCE = re.compile(r"^(\s*)(`{3,}|~{3,})(.*)$")


@dataclass
class NoiseOptions:
    traceback_keep_frames: int = 3
    max_code_block_lines: int = 80


def strip_html_comments(text: str) -> str:
    return _HTML_COMMENT.sub("", text)


def summarize_collect_env(text: str) -> str:
    """One-line summary of `python collect_env.py` output."""

    def field(*names: str) -> str | None:
        for name in names:
            m = re.search(rf"(?im)^\s*{re.escape(name)}\s*:\s*(\S.*?)\s*$", text)
            if m and m.group(1).strip() not in {"N/A", "None", "Could not collect"}:
                return m.group(1).strip()
        return None

    gpus = Counter(m.strip() for m in re.findall(r"(?m)^\s*GPU \d+:\s*(.+)$", text))
    parts = []
    for label, val in (
        ("vLLM", field("vLLM Version")),
        ("PyTorch", field("PyTorch version")),
        ("CUDA", field("CUDA runtime version", "CUDA used to build PyTorch")),
        ("ROCm", field("ROCM used to build PyTorch")),
        ("Python", field("Python version")),
        ("OS", field("OS")),
    ):
        if val:
            parts.append(f"{label} {val.split(' (')[0]}" if label == "Python" else f"{label} {val}")
    if gpus:
        parts.append("GPU " + ", ".join(f"{n}x {name}" for name, n in sorted(gpus.items())))
    return "_Environment (collect_env): " + (" · ".join(parts) or "details omitted") + "_"


def _is_env_dump(text: str) -> bool:
    return sum(marker in text for marker in _ENV_MARKERS) >= 1 and (
        "Collecting environment information" in text
        or ("PyTorch version" in text and ("CUDA" in text or "ROCM" in text or "OS:" in text))
    )


def summarize_traceback(
    lines: list[str], start: int, keep_frames: int, has_header: bool = True
) -> tuple[int, list[str]]:
    """Summarize the traceback at `lines[start]` (its header, or its first frame when the
    header wasn't pasted). Returns (next_index, lines)."""
    n = len(lines)
    frames: list[list[str]] = []
    j = start + 1 if has_header else start
    while j < n:
        s = lines[j]
        if _FRAME.match(s):
            frames.append([s])
        elif s[:1] in (" ", "\t") and s.strip() and frames:
            if not _CARETS.match(s) and len(frames[-1]) < 2:
                frames[-1].append(s)
        elif s.strip() and frames and len(frames[-1]) == 1 and j + 1 < n and _FRAME.match(lines[j + 1]):
            # code line whose indentation was lost (traceback pasted outside a code fence)
            frames[-1].append(s)
        else:
            break
        j += 1
    error_lines: list[str] = []
    while j < n and lines[j].strip() and not TB_HEADER.match(lines[j]) and not _FRAME.match(lines[j]):
        if len(error_lines) < 5:
            error_lines.append(lines[j])
        j += 1
    if not has_header and len(frames) <= keep_frames + 2:
        return j, lines[start:j]  # short frame excerpt: keep as pasted
    out = [lines[start].strip()] if has_header else []
    omitted = len(frames) - keep_frames
    if omitted > 0:
        out.append(f"  [... {omitted} frames truncated ...]")
    for frame in frames[-keep_frames:] if keep_frames else []:
        out.extend(frame)
    out.extend(error_lines)
    return j, out


def _truncate_run(run: list[str], max_lines: int) -> list[str]:
    if len(run) <= max_lines:
        return run
    head, tail = run[:10], run[-10:]
    middle = run[10:-10]
    errors = list(dict.fromkeys(line for line in middle if _ERRORISH.search(line)))[:10]
    out = head + [f"[... {len(middle) - len(errors)} lines truncated ...]"]
    if errors:
        out += errors + ["[...]"]
    return out + tail


def compress_lines(lines: list[str], opts: NoiseOptions, prose: bool = False) -> list[str]:
    """Summarize tracebacks; in code blocks also truncate long non-traceback runs."""
    has_tb = any(
        TB_HEADER.match(_LOG_PREFIX.sub("", line)) or _FRAME.match(_LOG_PREFIX.sub("", line))
        for line in lines
    )
    if has_tb:
        lines = [_LOG_PREFIX.sub("", line) for line in lines]
    out: list[str] = []
    run: list[str] = []
    i = 0

    def flush() -> None:
        out.extend(run if prose else _truncate_run(run, opts.max_code_block_lines))
        run.clear()

    while i < len(lines):
        if TB_HEADER.match(lines[i]):
            flush()
            i, summary = summarize_traceback(lines, i, opts.traceback_keep_frames)
            out.extend(summary)
        elif _FRAME.match(lines[i]):  # traceback pasted without its header
            flush()
            i, summary = summarize_traceback(lines, i, opts.traceback_keep_frames, has_header=False)
            out.extend(summary)
        else:
            run.append(lines[i])
            i += 1
    flush()
    return out


def split_fences(text: str) -> list[tuple[bool, list[str]]]:
    """Split markdown into (is_code, lines) segments. Code segments include fence lines."""
    segments: list[tuple[bool, list[str]]] = []
    cur: list[str] = []
    fence: str | None = None
    for line in text.split("\n"):
        m = _FENCE.match(line)
        if fence is None and m:
            if cur:
                segments.append((False, cur))
            cur, fence = [line], m.group(2)
        elif (
            fence is not None
            and m
            and m.group(2).startswith(fence[0] * len(fence))
            and not m.group(3).strip()
        ):
            cur.append(line)
            segments.append((True, cur))
            cur, fence = [], None
        else:
            cur.append(line)
    if cur:
        segments.append((fence is not None, cur))
    return segments


def _replace_env_dumps(text: str) -> str:
    def repl_details(m: re.Match[str]) -> str:
        return summarize_collect_env(m.group(1)) if _is_env_dump(m.group(1)) else m.group(0)

    text = _DETAILS.sub(repl_details, text)
    out = []
    for is_code, lines in split_fences(text):
        block = "\n".join(lines)
        if is_code:
            out.append(summarize_collect_env(block) if _is_env_dump(block) else block)
        else:
            out.append(_replace_unfenced_env(lines))
    return "\n".join(out)


_PKG_LINE = re.compile(r"^\s*\[(?:pip3?|conda)\]\s+(\S+)")
_KEY_PACKAGES = re.compile(
    r"^(?:vllm|torch|transformers|triton|flashinfer|xformers|nvidia-nccl)", re.IGNORECASE
)


def collapse_package_lists(text: str) -> str:
    """Bare `[pip3] pkg==x` / `[conda] pkg x` lists (env output pasted without its header):
    keep vllm/torch/transformers/triton/flashinfer lines, count the rest."""
    lines = text.split("\n")
    out: list[str] = []
    i = 0
    while i < len(lines):
        j = i
        while j < len(lines) and _PKG_LINE.match(lines[j]):
            j += 1
        if j - i >= 5:
            key = [ln.strip() for ln in lines[i:j] if _KEY_PACKAGES.match(_PKG_LINE.match(ln).group(1))]
            out += key + [f"[... {j - i - len(key)} package lines omitted ...]"]
            i = j
        else:
            out.append(lines[i])
            i += 1
    return "\n".join(out)


def _replace_unfenced_env(lines: list[str]) -> str:
    """collect_env output pasted as plain text (older issues): it runs to the next heading."""
    out: list[str] = []
    i = 0
    while i < len(lines):
        if "Collecting environment information" in lines[i]:
            j = i + 1
            while j < len(lines) and not re.match(r"^\s*#{1,6}\s", lines[j]):
                j += 1
            out.append(summarize_collect_env("\n".join(lines[i:j])))
            i = j
        else:
            out.append(lines[i])
            i += 1
    return "\n".join(out)


def _remove_checklist(text: str) -> str:
    lines = text.split("\n")
    out: list[str] = []
    skipping = False
    for line in lines:
        if _CHECKLIST_HEADING.match(line):
            skipping = True
            continue
        if skipping and re.match(r"^#{1,6}\s", line):
            skipping = False
        if not skipping:
            out.append(line)
    return "\n".join(out)


def clean_markdown(text: str | None, opts: NoiseOptions | None = None) -> str:
    opts = opts or NoiseOptions()
    # \xa0: tracebacks pasted from web pages are often indented with non-breaking spaces
    text = (text or "").replace("\r\n", "\n").replace("\r", "\n").replace("\xa0", " ")
    text = strip_html_comments(text)
    text = _remove_checklist(text)
    text = _replace_env_dumps(text)
    text = collapse_package_lists(text)
    text = _IMG_MD.sub("", text)
    text = _IMG_HTML.sub("", text)
    text = _SUMMARY.sub(lambda m: f"**{m.group(1).strip()}**\n", text)

    out: list[str] = []
    for is_code, lines in split_fences(text):
        if is_code:
            closed = len(lines) > 1 and _FENCE.match(lines[-1]) is not None
            inner = lines[1:-1] if closed else lines[1:]
            out.append(lines[0])
            out.extend(compress_lines(inner, opts))
            out.append(lines[-1] if closed else lines[0].strip()[:3])
        else:
            prose = [_TAG.sub("", line) for line in lines]
            out.extend(compress_lines(prose, opts, prose=True))
    text = "\n".join(line.rstrip() for line in out)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()
