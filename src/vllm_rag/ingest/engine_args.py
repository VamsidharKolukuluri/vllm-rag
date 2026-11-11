"""Reconstruct the engine-arguments reference (`--8<-- "gen:engine-args"`) from source.

vLLM builds this block at docs-build time by importing vLLM (with torch mocked) and walking
argparse. Doing the same here would mean installing vLLM's dependency tree per tag, so it
is reconstructed statically with `ast` instead:

- `vllm/engine/arg_utils.py`, `*EngineArgs.add_cli_args`: the CLI flags in order, their
  argument group, and which config field each one is bound to
  (`group.add_argument("--max-model-len", **model_kwargs["max_model_len"])` together with
  `model_kwargs = get_kwargs(ModelConfig)`), plus any explicit help/default/choices.
- `vllm/config/*.py`: each config dataclass's field type, default and attribute docstring.
  These attribute docstrings are the help text vLLM itself shows (`get_attr_docs`).

Nothing is imported or executed. A flag whose binding can't be resolved is still listed,
with whatever explicit kwargs it has. `stats` reports how many flags have help text.
"""

from __future__ import annotations

import ast
import logging
import textwrap
from collections.abc import Callable
from dataclasses import dataclass, field

log = logging.getLogger(__name__)

NOTE = (
    "_Reconstructed by vllm-rag from `vllm/engine/arg_utils.py` and `vllm/config/` at this "
    "release (vLLM generates this section at docs-build time)._"
)


@dataclass
class ConfigField:
    type: str | None
    default: str | None
    doc: str | None


@dataclass
class ConfigClass:
    doc: str | None
    bases: list[str]
    fields: dict[str, ConfigField]


@dataclass
class CliArg:
    flags: list[str]
    group: str
    config: str | None = None
    field: str | None = None
    help: str | None = None
    default: str | None = None
    choices: str | None = None
    action: str | None = None
    deprecated: bool = False


@dataclass
class Section:
    name: str
    args: list[CliArg] = field(default_factory=list)
    group_docs: dict[str, str | None] = field(default_factory=dict)


# ----------------------------------------------------------------------- config classes


def _default_expr(value: ast.expr | None) -> str | None:
    if value is None:
        return None
    if isinstance(value, ast.Call) and getattr(value.func, "id", getattr(value.func, "attr", "")) in (
        "field",
        "Field",
    ):
        for kw in value.keywords:
            if kw.arg == "default":
                return ast.unparse(kw.value)
            if kw.arg == "default_factory":
                factory = ast.unparse(kw.value)
                return {"list": "[]", "dict": "{}", "set": "set()"}.get(factory, f"{factory}()")
        if value.args:
            return ast.unparse(value.args[0])
        return None
    return ast.unparse(value)


def parse_config_sources(sources: dict[str, str]) -> tuple[dict[str, ConfigClass], dict[str, list[str]]]:
    """Index config dataclasses and module-level `Literal[...]` aliases by name."""
    classes: dict[str, ConfigClass] = {}
    literals: dict[str, list[str]] = {}
    for path, src in sorted(sources.items()):
        try:
            tree = ast.parse(src)
        except SyntaxError as exc:
            log.warning("cannot parse %s: %s", path, exc)
            continue
        for node in tree.body:
            if isinstance(node, (ast.Assign, ast.AnnAssign)):
                target = node.targets[0] if isinstance(node, ast.Assign) else node.target
                choices = _literal_choices(node.value)
                if isinstance(target, ast.Name) and choices is not None:
                    literals[target.id] = choices
            elif isinstance(node, ast.ClassDef):
                classes[node.name] = _parse_class(node)
    return classes, literals


def _literal_choices(value: ast.expr | None) -> list[str] | None:
    if (
        isinstance(value, ast.Subscript)
        and getattr(value.value, "id", getattr(value.value, "attr", None)) == "Literal"
    ):
        elts = value.slice.elts if isinstance(value.slice, ast.Tuple) else [value.slice]
        return [ast.unparse(e) for e in elts]
    return None


def _parse_class(node: ast.ClassDef) -> ConfigClass:
    fields: dict[str, ConfigField] = {}
    body = node.body
    for i, stmt in enumerate(body):
        if isinstance(stmt, ast.AnnAssign) and isinstance(stmt.target, ast.Name):
            doc = None
            nxt = body[i + 1] if i + 1 < len(body) else None
            if (
                isinstance(nxt, ast.Expr)
                and isinstance(nxt.value, ast.Constant)
                and isinstance(nxt.value.value, str)
            ):
                doc = _clean_doc(nxt.value.value)
            fields[stmt.target.id] = ConfigField(ast.unparse(stmt.annotation), _default_expr(stmt.value), doc)
    return ConfigClass(
        doc=_clean_doc(ast.get_docstring(node) or "") or None,
        bases=[ast.unparse(b).split(".")[-1] for b in node.bases],
        fields=fields,
    )


def _clean_doc(doc: str) -> str:
    lines = doc.strip().splitlines()
    if len(lines) > 1:
        lines = [lines[0], *textwrap.dedent("\n".join(lines[1:])).splitlines()]
    return "\n".join(lines).strip()


def resolve_field(classes: dict[str, ConfigClass], cls: str, name: str, depth: int = 0) -> ConfigField | None:
    c = classes.get(cls)
    if c is None or depth > 8:
        return None
    if name in c.fields:
        own = c.fields[name]
        if own.doc is None:  # docstring may live on a base class
            for base in c.bases:
                inherited = resolve_field(classes, base, name, depth + 1)
                if inherited and inherited.doc:
                    return ConfigField(own.type, own.default, inherited.doc)
        return own
    for base in c.bases:
        found = resolve_field(classes, base, name, depth + 1)
        if found:
            return found
    return None


# ----------------------------------------------------------------------- CLI arguments


def _const_str(node: ast.expr, strings: dict[str, str]) -> str | None:
    if isinstance(node, ast.Name) and node.id in strings:
        return strings[node.id]
    try:
        value = ast.literal_eval(node)
    except (ValueError, SyntaxError, TypeError):
        return None
    return value if isinstance(value, str) else None


def parse_cli_args(src: str) -> list[Section]:
    tree = ast.parse(src)
    strings: dict[str, str] = {}
    for node in tree.body:
        if isinstance(node, ast.Assign) and isinstance(node.targets[0], ast.Name):
            s = _const_str(node.value, {})
            if s is not None:
                strings[node.targets[0].id] = s

    sections = []
    for cls in tree.body:
        if not (isinstance(cls, ast.ClassDef) and cls.name.endswith("EngineArgs")):
            continue
        for fn in cls.body:
            if isinstance(fn, ast.FunctionDef) and fn.name == "add_cli_args":
                section = Section(cls.name)
                _walk(fn.body, section, strings, kwargs_vars={}, groups={})
                if section.args:
                    sections.append(section)
    return sections


def _walk(stmts, section: Section, strings, kwargs_vars: dict, groups: dict) -> None:
    for stmt in stmts:
        if isinstance(stmt, ast.Assign) and isinstance(stmt.targets[0], ast.Name):
            target, value = stmt.targets[0].id, stmt.value
            if _is_call(value, "get_kwargs") and value.args:
                kwargs_vars[target] = (ast.unparse(value.args[0]), None)
            elif isinstance(value, ast.Subscript) and _is_call(value.value, "get_kwargs"):
                key = _const_str(value.slice, strings)
                kwargs_vars[target] = (ast.unparse(value.value.args[0]), key)
            elif _is_call(value, "add_argument_group"):
                title = None
                desc_cls = None
                for kw in value.keywords:
                    if kw.arg == "title":
                        title = _const_str(kw.value, strings)
                    elif kw.arg == "description" and isinstance(kw.value, ast.Attribute):
                        desc_cls = ast.unparse(kw.value.value)
                if title is None and value.args:
                    title = _const_str(value.args[0], strings)
                groups[target] = title or target
                section.group_docs.setdefault(groups[target], desc_cls)
        elif isinstance(stmt, ast.Expr) and _is_call(stmt.value, "add_argument"):
            section.args.append(_cli_arg(stmt.value, strings, kwargs_vars, groups))
        for attr in ("body", "orelse", "finalbody"):
            inner = getattr(stmt, attr, None)
            if isinstance(inner, list) and not isinstance(stmt, (ast.FunctionDef, ast.ClassDef)):
                _walk(inner, section, strings, kwargs_vars, groups)


def _is_call(node: ast.expr, name: str) -> bool:
    return isinstance(node, ast.Call) and (
        getattr(node.func, "attr", None) == name or getattr(node.func, "id", None) == name
    )


def _cli_arg(call: ast.Call, strings, kwargs_vars: dict, groups: dict) -> CliArg:
    owner = getattr(call.func, "value", None)
    group = groups.get(owner.id, "Other") if isinstance(owner, ast.Name) else "Other"
    arg = CliArg(
        flags=[s for a in call.args if (s := _const_str(a, strings)) and s.startswith("-")], group=group
    )
    for kw in call.keywords:
        if kw.arg is None:  # **xxx_kwargs["field"] or **xxx_kwargs (bound to one field)
            v = kw.value
            if isinstance(v, ast.Subscript) and isinstance(v.value, ast.Name) and v.value.id in kwargs_vars:
                arg.config = kwargs_vars[v.value.id][0]
                arg.field = _const_str(v.slice, strings)
            elif isinstance(v, ast.Name) and v.id in kwargs_vars:
                arg.config, arg.field = kwargs_vars[v.id]
        elif kw.arg == "help":
            arg.help = _const_str(kw.value, strings) or ast.unparse(kw.value)
        elif kw.arg == "default":
            arg.default = ast.unparse(kw.value)
        elif kw.arg == "choices":
            arg.choices = ast.unparse(kw.value)
        elif kw.arg == "action":
            arg.action = ast.unparse(kw.value)
        elif kw.arg == "deprecated":
            arg.deprecated = ast.unparse(kw.value) == "True"
    return arg


# --------------------------------------------------------------------------- render


def render_engine_args(read: Callable[[str], str | None], config_paths: list[str]) -> tuple[str, dict]:
    """Markdown for the engine-args block, plus coverage stats."""
    arg_src = read("vllm/engine/arg_utils.py")
    if not arg_src:
        raise FileNotFoundError("vllm/engine/arg_utils.py")
    classes, literals = parse_config_sources({p: s for p in config_paths if (s := read(p))})
    sections = parse_cli_args(arg_src)
    stats = {"flags": 0, "with_help": 0, "bound_to_config": 0, "unresolved_fields": []}
    out = [NOTE, ""]
    for section in sections:
        out += [f"## {section.name}", ""]
        current_group = None
        for arg in section.args:
            if not arg.flags:
                continue
            stats["flags"] += 1
            if arg.group != current_group:
                current_group = arg.group
                out += [f"### {current_group}", ""]
                desc_cls = section.group_docs.get(current_group)
                if desc_cls and classes.get(desc_cls) and classes[desc_cls].doc:
                    out += [classes[desc_cls].doc, ""]
            cfg = resolve_field(classes, arg.config, arg.field) if arg.config and arg.field else None
            if arg.config and arg.field:
                if cfg:
                    stats["bound_to_config"] += 1
                else:
                    stats["unresolved_fields"].append(f"{arg.config}.{arg.field}")
            help_text = arg.help or (cfg.doc if cfg else None)
            if help_text:
                stats["with_help"] += 1
            out += [f"#### {', '.join(f'`{f}`' for f in arg.flags)}", ""]
            if arg.deprecated:
                out += ["**Deprecated.**", ""]
            if help_text:
                out += [help_text, ""]
            details = []
            choices = arg.choices or _choices_from_type(cfg.type if cfg else None, literals)
            if choices:
                details.append(f"Possible choices: {choices}")
            if cfg and cfg.type:
                details.append(f"Type: `{cfg.type}`")
            default = arg.default if arg.default is not None else (cfg.default if cfg else None)
            if default is not None and "SUPPRESS" not in default:
                details.append(f"Default: `{default}`")
            if arg.config and arg.field:
                details.append(f"Config: `{arg.config}.{arg.field}`")
            if details:
                out += [f"- {d}" for d in details] + [""]
    return "\n".join(out).rstrip() + "\n", stats


def _choices_from_type(type_str: str | None, literals: dict[str, list[str]]) -> str | None:
    if not type_str:
        return None
    choices: list[str] = []
    try:
        node = ast.parse(type_str, mode="eval").body
    except SyntaxError:
        return None

    def expand(items: list[str], seen: frozenset[str]) -> list[str]:
        # Literal aliases nest: RunnerOption = Literal["auto", RunnerType]
        out: list[str] = []
        for item in items:
            if item in literals and item not in seen:
                out += expand(literals[item], seen | {item})
            else:
                out.append(item)
        return out

    for sub in ast.walk(node):
        direct = _literal_choices(sub)
        if direct:
            choices += expand(direct, frozenset())
        elif isinstance(sub, ast.Name) and sub.id in literals:
            choices += expand([sub.id], frozenset())
    return ", ".join(f"`{c}`" for c in dict.fromkeys(choices)) if choices else None
