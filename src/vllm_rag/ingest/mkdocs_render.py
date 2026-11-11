"""Render vLLM's MkDocs-flavoured markdown into plain, self-contained markdown.

What the raw `.md` files contain that a reader of the built site never sees:
- `pymdownx.snippets` includes (`--8<-- "path"`, `"path:section"`, `"path:10:20"`), with
  `--8<-- [start:x]` / `[end:x]` section markers, resolved from the repo root at the same tag.
- admonitions (`!!! note "Title"`, collapsible `??? code`), and content tabs (`=== "pip"`),
  whose bodies are indented by 4 spaces.
- `attr_list` braces (`{ align="center" }`), `md_in_html` HTML, front matter.
- `gh-file:` / `gh-pr:` link schemes (from docs/mkdocs/hooks/url_schemes.py), relative
  `.md` links, and mkdocs-autorefs links (`[text][vllm.PoolingParams]`).

Links are rendered with a `VERSION_TOKEN` placeholder so pages that are identical across
tags hash identically; the caller substitutes the real tag afterwards.
"""

from __future__ import annotations

import posixpath
import re
from collections.abc import Callable
from dataclasses import dataclass, field

import yaml

VERSION_TOKEN = "@@VERSION@@"
REPO_URL = "https://github.com/vllm-project/vllm"

_SNIPPET = re.compile(r'^(?P<indent>[ \t]*)(?P<esc>;)?--8<--[ \t]+"(?P<spec>[^"]+)"[ \t]*$')
_SNIPPET_BLOCK = re.compile(r"^(?P<indent>[ \t]*)--8<--[ \t]*$")
_SECTION_MARK = re.compile(r"--8<--\s*\[(start|end):([\w.-]+)\]")
_ADMONITION = re.compile(
    r'^(?P<indent>[ \t]*)(?P<kind>!!!|\?\?\?\+?)[ \t]+(?P<type>[\w-]+)(?:[ \t]+[\w-]+)*(?:[ \t]+"(?P<title>[^"]*)")?[ \t]*$'
)
_TAB = re.compile(r'^(?P<indent>[ \t]*)===\+?[ \t]+"(?P<title>[^"]*)"[ \t]*$')
_FENCE = re.compile(r"^[ \t]*(`{3,}|~{3,})")
_FRONT_MATTER = re.compile(r"\A---\n(.*?)\n---\n", re.DOTALL)
_ATTR_AFTER = re.compile(r"(?<=[)\]*`_])\{[ \t]*[:#.\w][^{}\n]*\}")
_ATTR_HEADING = re.compile(r"[ \t]*\{[ \t]*[#.:][^{}\n]*\}[ \t]*$")
_IMAGE = re.compile(r"!\[[^\]]*\]\([^)]*\)(?:[ \t]*\{[^{}\n]*\})?")
_HTML = re.compile(
    r"</?(?:figure|figcaption|div|span|p|br|img|center|a|picture|source|details|summary|sup|sub|iframe|strong|em|b|i|kbd|button|script|style)\b[^>]*>",
    re.IGNORECASE,
)
_SUMMARY = re.compile(r"<summary[^>]*>(.*?)</summary>", re.IGNORECASE)
_SCRIPT = re.compile(r"<(script|style)\b[^>]*>.*?</\1>", re.IGNORECASE | re.DOTALL)
_AUTOREF = re.compile(r"\[([^\]\n]+)\]\[([\w.]+)\]")
_AUTOREF_EMPTY = re.compile(r"\[([\w.`]+)\]\[\]")
_LINK = re.compile(r"(?<!!)\[(?P<text>[^\]\n]*)\]\((?P<target>[^)\s]+)(?:\s+\"[^\"]*\")?\)")
_GH_SCHEMES = {
    "gh-file": f"{REPO_URL}/blob/{VERSION_TOKEN}/{{}}",
    "gh-dir": f"{REPO_URL}/tree/{VERSION_TOKEN}/{{}}",
    "gh-pr": f"{REPO_URL}/pull/{{}}",
    "gh-issue": f"{REPO_URL}/issues/{{}}",
    "gh-project": "https://github.com/orgs/vllm-project/projects/{}",
}


@dataclass
class RenderResult:
    title: str
    body: str
    includes: list[str] = field(default_factory=list)
    missing_includes: list[str] = field(default_factory=list)
    # `--8<-- "gen:<key>"` markers: filled by vLLM's docs/mkdocs/gen_files scripts at build
    # time (they import vllm), so the content isn't in the repo. Left as a visible marker.
    generated_omitted: list[str] = field(default_factory=list)
    # gen: blocks rebuilt from source by this pipeline (see engine_args.py)
    generated_reconstructed: list[str] = field(default_factory=list)


def page_url(docs_rel_path: str, site_url: str) -> str:
    """docs-relative path -> URL with VERSION_TOKEN (mkdocs use_directory_urls)."""
    base = site_url.replace("{version}", VERSION_TOKEN)
    stem = docs_rel_path[:-3] if docs_rel_path.endswith(".md") else docs_rel_path
    if stem == "README" or stem == "index":
        stem = ""
    elif stem.endswith("/README") or stem.endswith("/index"):
        stem = stem.rsplit("/", 1)[0]
    return base + (stem + "/" if stem else "")


# ------------------------------------------------------------------- snippets


class SnippetResolver:
    def __init__(
        self,
        read: Callable[[str], str | None],
        max_depth: int = 6,
        generated: dict[str, str] | None = None,
    ) -> None:
        self.read = read
        self.max_depth = max_depth
        self.generated = generated or {}

    def expand(self, text: str, result: RenderResult, depth: int = 0) -> str:
        out: list[str] = []
        lines = text.split("\n")
        i = 0
        while i < len(lines):
            line = lines[i]
            m = _SNIPPET.match(line)
            if m:
                if m.group("esc"):
                    out.append(line.replace(";--8<--", "--8<--", 1))
                else:
                    out.extend(self._include(m.group("spec"), m.group("indent"), result, depth))
                i += 1
                continue
            mb = _SNIPPET_BLOCK.match(line)
            if mb:
                # Block form: file paths on following lines until a closing `--8<--`.
                j = i + 1
                specs = []
                while j < len(lines) and not _SNIPPET_BLOCK.match(lines[j]):
                    if lines[j].strip():
                        specs.append(lines[j].strip())
                    j += 1
                if j < len(lines):
                    for spec in specs:
                        out.extend(self._include(spec, mb.group("indent"), result, depth))
                    i = j + 1
                    continue
            if _SECTION_MARK.search(line):
                i += 1
                continue
            out.append(line)
            i += 1
        return "\n".join(out)

    def _include(self, spec: str, indent: str, result: RenderResult, depth: int) -> list[str]:
        path, _, selector = spec.partition(":")
        if path == "gen":
            if selector in self.generated:
                result.generated_reconstructed.append(selector)
                return [
                    indent + ln if ln.strip() else ""
                    for ln in self.generated[selector].rstrip("\n").split("\n")
                ]
            result.generated_omitted.append(selector)
            return [f"{indent}_[Build-time generated content omitted: {selector}]_"]
        content = self.read(path)
        if content is None or depth >= self.max_depth:
            result.missing_includes.append(spec)
            return []
        if path not in result.includes:
            result.includes.append(path)
        content = select_snippet(content, selector)
        content = self.expand(content, result, depth + 1)
        return [indent + ln if ln.strip() else "" for ln in content.rstrip("\n").split("\n")]


def snippet_paths(text: str) -> set[str]:
    """Paths referenced by snippet includes in `text` (for pre-exporting from git)."""
    paths = {
        m.group("spec").partition(":")[0]
        for m in map(_SNIPPET.match, text.split("\n"))
        if m and not m.group("esc")
    }
    paths.discard("gen")
    lines = text.split("\n")
    for i, line in enumerate(lines):
        if _SNIPPET_BLOCK.match(line):
            j = i + 1
            while j < len(lines) and not _SNIPPET_BLOCK.match(lines[j]):
                if lines[j].strip() and '"' not in lines[j]:
                    paths.add(lines[j].strip().partition(":")[0])
                j += 1
    return paths


def select_snippet(content: str, selector: str) -> str:
    lines = content.split("\n")
    if selector:
        parts = selector.split(":")
        if parts[0].isdigit() or (parts[0] == "" and len(parts) > 1):
            start = int(parts[0]) if parts[0] else 1
            end = int(parts[1]) if len(parts) > 1 and parts[1] else len(lines)
            lines = lines[max(start, 1) - 1 : end]
        else:
            name = selector
            inside = False
            picked: list[str] = []
            for ln in lines:
                m = _SECTION_MARK.search(ln)
                if m and m.group(2) == name:
                    if m.group(1) == "start":
                        inside = True
                        continue
                    break
                if inside:
                    picked.append(ln)
            lines = picked
    return "\n".join(ln for ln in lines if not _SECTION_MARK.search(ln))


# --------------------------------------------------------- admonitions / tabs


def _indent_width(s: str) -> int:
    return len(s.expandtabs(4)) - len(s.expandtabs(4).lstrip(" "))


def flatten_blocks(text: str) -> str:
    """Turn admonitions and content tabs into a bold label + dedented body."""
    lines = text.split("\n")
    out: list[str] = []
    i = 0
    in_fence: str | None = None
    while i < len(lines):
        line = lines[i]
        fm = _FENCE.match(line)
        if in_fence:
            out.append(line)
            if fm and fm.group(1)[0] == in_fence[0] and len(fm.group(1)) >= len(in_fence):
                in_fence = None
            i += 1
            continue
        if fm:
            in_fence = fm.group(1)
            out.append(line)
            i += 1
            continue
        am = _ADMONITION.match(line)
        tm = None if am else _TAB.match(line)
        if not (am or tm):
            out.append(line)
            i += 1
            continue
        m = am or tm
        indent = m.group("indent")
        base = _indent_width(indent)
        j = i + 1
        body: list[str] = []
        while j < len(lines):
            ln = lines[j]
            if ln.strip() == "" or _indent_width(ln) >= base + 4:
                body.append(ln)
                j += 1
            else:
                break
        while body and not body[-1].strip():
            body.pop()
        dedented = [_dedent(ln, base + 4) for ln in body]
        inner = flatten_blocks("\n".join(dedented))
        if am:
            kind = am.group("type").replace("-", " ").title()
            title = am.group("title")
            label = f"**{kind}: {title}**" if title and title.lower() != kind.lower() else f"**{kind}:**"
            if title == "":
                label = ""
        else:
            label = f"**{tm.group('title')}:**"
        if out and out[-1].strip():
            out.append("")
        if label:
            out.append(indent + label)
            out.append("")
        out.extend(indent + ln if ln.strip() else "" for ln in inner.split("\n"))
        out.append("")
        i = j
    return "\n".join(out)


def _dedent(line: str, width: int) -> str:
    expanded = line.expandtabs(4)
    strip = min(width, len(expanded) - len(expanded.lstrip(" ")))
    return expanded[strip:]


# ---------------------------------------------------------------- inline


def _resolve_link(target: str, page_rel: str, site_url: str) -> str | None:
    scheme, sep, rest = target.partition(":")
    if sep and scheme in _GH_SCHEMES:
        return _GH_SCHEMES[scheme].format(rest)
    if re.match(r"^[a-z][a-z0-9+.-]*:", target) or target.startswith("#"):
        return target if not target.startswith("#") else None
    path, _, anchor = target.partition("#")
    resolved = posixpath.normpath(posixpath.join(posixpath.dirname(page_rel), path))
    if resolved.startswith("../"):
        # Points outside docs/ (e.g. ../../examples/foo.py): link to the repo file.
        repo_path = posixpath.normpath(posixpath.join("docs", posixpath.dirname(page_rel), path))
        return f"{REPO_URL}/blob/{VERSION_TOKEN}/{repo_path}"
    if resolved.endswith(".md"):
        return page_url(resolved, site_url) + (f"#{anchor}" if anchor else "")
    return None  # asset (image, svg, ...) inside docs: keep the text only


def clean_inline(text: str, page_rel: str, site_url: str) -> str:
    out: list[str] = []
    in_fence: str | None = None
    for line in text.split("\n"):
        fm = _FENCE.match(line)
        if in_fence:
            out.append(line)
            if fm and fm.group(1)[0] == in_fence[0] and len(fm.group(1)) >= len(in_fence):
                in_fence = None
            continue
        if fm:
            in_fence = fm.group(1)
            out.append(line)
            continue
        if line.strip() == "[TOC]":
            continue
        line = _SCRIPT.sub("", line)
        line = _SUMMARY.sub(lambda m: f"**{m.group(1).strip()}**", line)
        line = _IMAGE.sub("", line)
        line = _HTML.sub("", line)
        line = _ATTR_AFTER.sub("", line)
        line = _ATTR_HEADING.sub("", line) if line.lstrip().startswith("#") else line
        line = _AUTOREF_EMPTY.sub(r"\1", line)
        line = _AUTOREF.sub(r"\1", line)

        def link(m: re.Match[str]) -> str:
            url = _resolve_link(m.group("target"), page_rel, site_url)
            return f"[{m.group('text')}]({url})" if url else m.group("text")

        line = _LINK.sub(link, line)
        out.append(line.rstrip())
    text = "\n".join(out)
    return re.sub(r"\n{3,}", "\n\n", text).strip() + "\n"


def render_page(
    raw: str,
    page_rel: str,
    read: Callable[[str], str | None],
    site_url: str,
    generated: dict[str, str] | None = None,
) -> RenderResult:
    """Render a docs page. `page_rel` is relative to docs/; `read` takes repo-root paths."""
    result = RenderResult(title="", body="")
    fm_title = None
    m = _FRONT_MATTER.match(raw)
    if m:
        try:
            meta = yaml.safe_load(m.group(1)) or {}
            fm_title = meta.get("title") if isinstance(meta, dict) else None
        except yaml.YAMLError:
            pass
        raw = raw[m.end() :]
    text = SnippetResolver(read, generated=generated).expand(raw.replace("\r\n", "\n"), result)
    text = flatten_blocks(text)
    body = clean_inline(text, page_rel, site_url)
    h1 = re.search(r"(?m)^#[ \t]+(.+?)[ \t]*$", body)
    title = fm_title or (h1.group(1).strip() if h1 else None)
    if not title:
        stem = posixpath.basename(posixpath.dirname(page_rel) if page_rel.endswith("README.md") else page_rel)
        title = stem.removesuffix(".md").replace("_", " ").title() or "vLLM"
    result.title = re.sub(r"[*`]", "", title)
    result.body = body
    return result
