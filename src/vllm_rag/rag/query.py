"""Query preprocessing for issue-style questions.

Real user questions arrive as GitHub-issue bodies: template headings, a collect_env summary,
pasted code and logs. Modes:
- raw:   unchanged.
- title: the first line only (issue titles are usually a one-line statement of the problem).
- clean: title + question prose, dropping fenced code, the env summary line, issue-template
         headings and HTML, clipped to `max_chars`.
Short synthetic queries (a single line) are unaffected by every mode.
"""

from __future__ import annotations

import re

from ..ingest.noise import split_fences

_TEMPLATE_HEADING = re.compile(
    r"^#{1,6}\s*(?:🐛\s*)?(?:your current environment|describe the bug|how would you like to use vllm|"
    r"motivation|the feature, motivation and pitch|proposal to improve performance|"
    r"report of performance regression|misc discussion on performance|anything you want to discuss.*|"
    r"alternatives|additional context|before submitting.*|model input dumps|current environment.*)\s*:?\s*$",
    re.IGNORECASE,
)
_ENV_LINE = re.compile(r"^_?Environment \(collect_env\):.*$")


def preprocess_query(query: str, mode: str, max_chars: int = 1000) -> str:
    if mode == "raw":
        return query
    title, _, body = query.partition("\n\n")
    if mode == "title" or not body:
        return title
    if mode != "clean":
        raise ValueError(f"unknown query_mode: {mode}")
    prose = []
    for is_code, lines in split_fences(body):
        if is_code:
            continue
        for line in lines:
            if _TEMPLATE_HEADING.match(line.strip()) or _ENV_LINE.match(line.strip()):
                continue
            prose.append(re.sub(r"<[^>]+>", "", line))
    text = re.sub(r"\n{3,}", "\n\n", "\n".join(prose)).strip()
    return f"{title}\n\n{text}"[:max_chars].strip()
