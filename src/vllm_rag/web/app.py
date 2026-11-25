"""Local web UI for vllm-rag: ask a question, see the retrieved sources, stream the answer.

`vllm-rag serve` starts a stdlib HTTP server on 127.0.0.1 that serves one static page
(HTML/CSS/vanilla JS in ./static, no build step, no CDN) and a small JSON API:

- POST /api/ask: a Server-Sent Events stream. Sources are sent as soon as retrieval finishes
  (the same per-source BM25 retrieval as the MCP server's search_vllm); with an LLM configured
  the answer then streams token by token from the recommended answer pipeline
  (`answer_question`, by default config/experiments/answer_claude_bullets.yaml: Opus with
  Haiku source selection and release bullets), so the selected sources replace the first list
  before the answer starts. Without an API key it stays retrieval-only, which needs no model.
- GET /api/recorded, /api/recorded/item: recorded answers from the answer eval runs in
  data/eval*/answers/ (produced offline from the committed model responses by
  scripts/reproduce.sh), shown with their judge verdicts. No key or model needed.
- GET /api/results: headline numbers read from the committed reference/ summaries.
- GET /api/status: index, corpus and LLM availability.

Nothing here reimplements retrieval or answering: it calls the same code as the CLI and the
MCP server.
"""

from __future__ import annotations

import gc
import json
import logging
import os
import threading
import time
from collections.abc import Callable, Iterator
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from importlib.util import find_spec
from pathlib import Path
from queue import Empty, Queue
from typing import Any
from urllib.parse import parse_qs, urlparse

from ..ingest.versions import version_key
from ..mcp_server import _clip_question, _kind, _LazyTools, _span

log = logging.getLogger(__name__)

STATIC_DIR = Path(__file__).parent / "static"
STATIC_TYPES = {".html": "text/html", ".css": "text/css", ".js": "text/javascript", ".svg": "image/svg+xml"}
GROUP_OF = {"docs": "docs", "issue": "threads", "discussion": "threads", "release_notes": "release_notes"}
MAX_BODY = 64 * 1024
DEFAULT_ANSWER_CONFIG = Path("config/experiments/answer_claude_bullets.yaml")

# answer runs shown under "Recorded examples": (run name, its config, label)
RECORDED_RUNS = (
    (
        "ans_claude_bullets",
        Path("config/experiments/answer_claude_bullets.yaml"),
        "Held-out set: ANS-10, the recommended setup (250 questions)",
    ),
    (
        "fresh_claude_bullets",
        Path("config/experiments/fresh_claude_bullets.yaml"),
        "Fresh set: ANS-10b, labelled before any answer ran (250 questions)",
    ),
)

# names of the committed answer summaries -> experiment ids used in the README
RUN_LABELS = {
    "ans_base": "ANS-1 baseline (Qwen3-4B)",
    "ans_naive": "ANS-2 no version info in prompt",
    "ans_dedupe": "ANS-3 one version per docs page (default)",
    "ans_wide": "ANS-4 13 sources",
    "ans_strict": "ANS-5 stricter abstention rule",
    "ans_claude": "ANS-6 Claude Opus as the answerer",
    "ans_select": "ANS-7 4B + LLM-selected sources",
    "ans_claude_fill": "ANS-8b control: ANS-6 filled to 8 sources",
    "ans_claude_select": "ANS-8 Opus + LLM-selected sources",
    "ans_claude_bullets": "ANS-10 + release bullets (recommended)",
    "fresh_claude_select": "ANS-8 (fresh set)",
    "fresh_claude_bullets": "ANS-10 (fresh set, recommended)",
}
ANSWER_METRICS = (
    "judge_score",
    "gold_in_context",
    "cited_gold",
    "abstain_correct",
    "abstained_unanswerable",
    "abstained_answerable",
    "version_hit",
)


def _ms(start: float) -> int:
    return round((time.perf_counter() - start) * 1000)


def _fix_status(fixed_in: list[str], user_version: str | None) -> str | None:
    """'upgrade' when every listed fix release is newer than the user's version, 'included' when
    the user already has one, None when either is unknown."""
    if not fixed_in or not user_version:
        return None
    try:
        user = version_key(user_version)
        first = min(version_key(v) for v in fixed_in)
    except ValueError:
        return None
    if not user or not first:
        return None
    return "upgrade" if first > user else "included"


def source_json(s: Any, user_version: str | None, cited: set[int] | None = None) -> dict[str, Any]:
    """A rag.answer.Source for the page."""
    return {
        "n": s.n,
        "id": s.record_id,
        "type": s.source_type,
        "group": GROUP_OF.get(s.source_type, "other"),
        "kind": _kind(s.source_type),
        "title": s.title,
        "url": s.url,
        "versions": s.versions,
        "version_span": _span(s.versions) if s.versions else None,
        "fixed_in": s.fixed_in,
        "fix_status": _fix_status(s.fixed_in, user_version),
        "score": round(s.score, 3) if getattr(s, "score", None) is not None else None,
        "text": s.text[:4000],
        "cited": bool(cited and s.n in cited),
    }


KEEPALIVE_S = 2.0  # an SSE comment this often while waiting, so a closed page is noticed


class Cancelled(Exception):
    """The page that asked went away: stop the answer call."""


def sse(event: str, data: dict[str, Any]) -> bytes:
    return f"event: {event}\ndata: {json.dumps(data)}\n\n".encode()


class WebApp:
    """Everything the HTTP handler calls, independent of HTTP so it can be tested directly.

    `tools` (a mcp_server.VllmRagTools) and `answerer` ((retriever, llm)) can be injected; by
    default they load lazily from the configs, the same way the MCP server loads them.
    """

    def __init__(
        self,
        config: Path = Path("config/rag.yaml"),
        answer_config: Path | None = DEFAULT_ANSWER_CONFIG,
        use_llm: bool = True,
        root: Path = Path("."),
        tools: Any = None,
        answerer: tuple[Any, Any] | None = None,
        release_bullets: int = 3,
    ) -> None:
        self.config, self.answer_config, self.use_llm, self.root = config, answer_config, use_llm, root
        self._lazy = _LazyTools(config, answer_config, False, release_bullets)
        self._tools, self._answerer = tools, answerer
        # the retrievers keep per-call state (last selection, scores): one request at a time each
        self.tools_lock = threading.Lock()
        self.answer_lock = threading.Lock()
        self._recorded: dict[str, dict[str, Any]] = {}
        self._meta_cache: dict[str, dict[str, Any]] | None = None

    # -- lazily loaded pipeline -----------------------------------------------------------------
    @property
    def tools(self):
        if self._tools is None:
            self._tools = self._lazy.tools
        return self._tools

    @property
    def answerer(self):
        if self._answerer is None:
            self._answerer = self._lazy.answerer
        return self._answerer

    def llm_status(self) -> dict[str, Any]:
        if self._answerer is not None:  # injected (tests) or already loaded
            r, llm = self._answerer
            ident = llm.identity() if hasattr(llm, "identity") else {}
            return {"available": True, "backend": ident.get("backend"), "model": ident.get("model")}
        if not self.use_llm or self.answer_config is None:
            return {"available": False, "reason": "The server was started with --no-llm: retrieval only."}
        from ..rag.config import load_rag_config

        cfg = load_rag_config(self.answer_config)
        llm = cfg.answer.llm
        out: dict[str, Any] = {"backend": llm.backend, "model": llm.model, "config": str(self.answer_config)}
        if cfg.answer.llm_rerank.enabled:
            out["selector"] = cfg.answer.llm_rerank.llm.model
        if llm.backend == "claude":
            if find_spec("anthropic") is None:
                return {
                    **out,
                    "available": False,
                    "reason": "Answers need the Claude extra (uv sync --extra claude) and ANTHROPIC_API_KEY; retrieval needs neither.",
                }
            if not os.environ.get("ANTHROPIC_API_KEY"):
                return {
                    **out,
                    "available": False,
                    "reason": "No ANTHROPIC_API_KEY set, so answers are off; retrieval needs no key.",
                }
        elif llm.backend == "mlx" and find_spec("mlx_lm") is None:
            return {
                **out,
                "available": False,
                "reason": "Install the local-model extra: uv sync --extra local.",
            }
        return {**out, "available": True}

    def status(self) -> dict[str, Any]:
        out: dict[str, Any] = {"llm": self.llm_status()}
        try:
            tools = self.tools
            chunks = tools.r.store.chunks
            releases = {v for c in chunks if c["source_type"] == "release_notes" for v in c["versions"]}
            out["index"] = {"ready": True}
            out["docs_versions"] = sorted(tools.r.docs_versions, key=version_key, reverse=True)
            out["release_versions"] = sorted(releases, key=version_key, reverse=True)
            try:
                info = tools.corpus_info()
                out["corpus"] = {"snapshot_date": info.get("snapshot_date"), "records": info.get("records")}
            except (OSError, ValueError):
                out["corpus"] = None
        except (RuntimeError, FileNotFoundError, OSError) as e:
            out["index"] = {"ready": False, "error": str(e)}
        out["recorded"] = [
            {"name": name, "label": label, "available": self._run_dir(name, cfg) is not None}
            for name, cfg, label in RECORDED_RUNS
        ]
        return out

    # -- ask: an event stream ---------------------------------------------------------------------
    def ask_events(self, question: str, version: str | None = None, use_llm: bool = True) -> Iterator[bytes]:
        """SSE events: `sources` (retrieval, then again for the selected sources), `token`,
        `reset`, `answer`, `error`, and always a final `done` with the timings."""
        start = time.perf_counter()
        timings: dict[str, int | None] = {"sources_ms": None, "selected_ms": None, "first_token_ms": None}
        try:
            q = _clip_question(question)
        except ValueError as e:
            yield sse("error", {"message": str(e)})
            yield sse("done", {"timings": timings})
            return
        version = (version or "").strip().removeprefix("v") or None
        llm_on = use_llm and self.llm_status().get("available", False)

        try:
            with self.tools_lock:
                sources, resolved, how = self.tools.search_sources(q, version)
                note = self.tools._version_note(resolved, how)
        except (RuntimeError, FileNotFoundError, ValueError) as e:
            yield sse("error", {"message": str(e)})
            yield sse("done", {"timings": timings})
            return
        timings["sources_ms"] = _ms(start)
        yield sse(
            "sources",
            {
                "stage": "retrieved",
                "version": resolved,
                "version_how": how,
                "version_note": note,
                "llm": llm_on,
                "sources": [source_json(s, resolved) for s in sources],
                "ms": timings["sources_ms"],
            },
        )
        if not llm_on:
            yield sse("done", {"timings": {**timings, "total_ms": _ms(start)}})
            return

        # the answer pipeline runs in a thread and pushes events through a queue as they happen
        events: Queue[tuple[str, dict[str, Any]] | None] = Queue()
        # set when this generator is closed early (the browser disconnected): the callbacks then
        # raise, which skips the answer call or closes its model stream mid-answer
        cancel = threading.Event()

        def on_sources(srcs, resolved, how) -> None:
            if cancel.is_set():
                raise Cancelled
            timings["selected_ms"] = _ms(start)
            events.put(
                (
                    "sources",
                    {
                        "stage": "selected",
                        "version": resolved,
                        "version_how": how,
                        "version_note": self.tools._version_note(resolved, how),
                        "llm": True,
                        "sources": [source_json(s, resolved) for s in srcs],
                        "ms": timings["selected_ms"],
                    },
                )
            )

        def on_text(delta: str | None) -> None:
            if cancel.is_set():
                raise Cancelled
            if delta is None:
                events.put(("reset", {}))
                return
            if timings["first_token_ms"] is None:
                timings["first_token_ms"] = _ms(start)
            events.put(("token", {"text": delta}))

        def run() -> None:
            from ..rag.answer import answer_question

            try:
                with self.answer_lock:
                    retriever, llm = self.answerer
                    a = answer_question(retriever, llm, q, version, on_sources=on_sources, on_text=on_text)
                cited = set(a.citations)
                events.put(
                    (
                        "answer",
                        {
                            "text": a.text,
                            "abstained": a.abstained,
                            "citations": a.citations,
                            "invalid_citations": a.invalid_citations,
                            "version": a.version,
                            "sources": [source_json(s, a.version, cited) for s in a.sources],
                            "llm": {k: a.llm.get(k) for k in ("model", "cached", "seconds", "stop_reason")},
                            "selector": (a.selection or {}).get("model"),
                        },
                    )
                )
            except Cancelled:
                log.info("answer cancelled: the page disconnected")
            except Exception as e:  # API/budget errors: the sources already on the page stay useful
                log.warning("answer failed: %s: %s", type(e).__name__, e)
                events.put(("error", {"message": f"The answer model failed ({type(e).__name__}: {e})."}))
            finally:
                events.put(None)

        threading.Thread(target=run, daemon=True).start()
        try:
            while True:
                try:
                    item = events.get(timeout=KEEPALIVE_S)
                except Empty:
                    yield b": keep-alive\n\n"  # a write to a closed page fails here
                    continue
                if item is None:
                    break
                yield sse(*item)
            yield sse("done", {"timings": {**timings, "total_ms": _ms(start)}})
        finally:
            cancel.set()  # a no-op once the answer is done

    # -- recorded runs ------------------------------------------------------------------------------
    def _eval_dir(self, cfg_path: Path) -> Path:
        from ..rag.config import load_rag_config

        return load_rag_config(self.root / cfg_path).eval_dir

    def _run_dir(self, name: str, cfg_path: Path) -> Path | None:
        try:
            answers = self._eval_dir(cfg_path) / "answers"
        except (OSError, ValueError):
            return None
        for d in (answers / name, answers / f"repro_{name}"):
            if (d / "per_item.jsonl").exists():
                return d
        return None

    def _record_meta(self) -> dict[str, dict[str, Any]]:
        try:
            chunks = self.tools.r.store.chunks
        except (RuntimeError, FileNotFoundError, OSError):
            return {}
        if self._meta_cache is None:
            meta: dict[str, dict[str, Any]] = {}
            for c in chunks:
                meta.setdefault(c["record_id"], c)
            self._meta_cache = meta
        return self._meta_cache

    def _load_run(self, name: str) -> dict[str, Any] | None:
        if name in self._recorded:
            return self._recorded[name]
        spec = next((r for r in RECORDED_RUNS if r[0] == name), None)
        if spec is None:
            raise ValueError(f"unknown recorded run {name!r}")
        d = self._run_dir(name, spec[1])
        if d is None:
            return None
        questions = {}
        labelled = d.parent.parent / "labelled.jsonl"
        if labelled.exists():
            for line in labelled.open():
                row = json.loads(line)
                questions[row["id"]] = row
        judge = {}
        if (d / "judge.jsonl").exists():
            for line in (d / "judge.jsonl").open():
                row = json.loads(line)
                judge[row["id"]] = row
        items = {}
        for line in (d / "per_item.jsonl").open():
            row = json.loads(line)
            items[row["id"]] = {
                "item": row,
                "question": questions.get(row["id"], {}),
                "judge": judge.get(row["id"]),
            }
        run = {"name": name, "label": spec[2], "dir": str(d), "items": items}
        self._recorded[name] = run
        return run

    def recorded_list(self, name: str) -> dict[str, Any]:
        run = self._load_run(name)
        if run is None:
            return {"name": name, "available": False}
        rows = []
        for rid, e in run["items"].items():
            q = e["question"].get("query") or ""
            j = e["judge"] or {}
            rows.append(
                {
                    "id": rid,
                    "title": q.strip().split("\n", 1)[0][:200] or rid,
                    "version": e["item"].get("version") or e["question"].get("version"),
                    "answerable": e["item"].get("answerable"),
                    "abstained": e["item"].get("abstained"),
                    "verdict": _verdict(e["item"], j),
                }
            )
        return {"name": name, "label": run["label"], "available": True, "dir": run["dir"], "items": rows}

    def recorded_item(self, name: str, item_id: str) -> dict[str, Any]:
        run = self._load_run(name)
        if run is None or item_id not in run["items"]:
            raise KeyError(item_id)
        e = run["items"][item_id]
        it, q, j = e["item"], e["question"], e["judge"] or {}
        meta = self._record_meta()
        version = it.get("version") or q.get("version")
        cited = set(it.get("citations") or [])
        sources = []
        for n, rid in enumerate(it.get("sources") or [], start=1):
            c = meta.get(rid, {})
            st = c.get("source_type") or _type_from_id(rid)
            fixed = self.tools.r.fixed_in(rid) if meta else []
            versions = c.get("versions") or []
            sources.append(
                {
                    "n": n,
                    "id": rid,
                    "type": st,
                    "group": GROUP_OF.get(st, "other"),
                    "kind": _kind(st),
                    "title": c.get("title") or rid,
                    "url": c.get("url") or _url_from_id(rid),
                    "versions": versions,
                    "version_span": _span(versions) if versions else None,
                    "fixed_in": fixed,
                    "fix_status": _fix_status(fixed, version),
                    "score": None,
                    "text": None,
                    "cited": n in cited,
                }
            )
        num = item_id.rsplit(":", 1)[-1]
        return {
            "id": item_id,
            "issue_url": _url_from_id(item_id.removeprefix("labelled:")) if num.isdigit() else None,
            "question": q.get("query"),
            "version": version,
            "answerable": it.get("answerable"),
            "verdict": _verdict(it, j),
            "gold_answer": q.get("answer"),
            "answer": {
                "text": it.get("answer") or "",
                "abstained": it.get("abstained"),
                "citations": it.get("citations") or [],
                "model": (it.get("llm") or {}).get("model"),
                "selector": (it.get("selection") or {}).get("model"),
            },
            "judge": {
                "verdict": j.get("verdict"),
                "reason": j.get("reason"),
                "model": (j.get("llm") or {}).get("model"),
            }
            if j
            else None,
            "sources": sources,
        }

    # -- results ------------------------------------------------------------------------------------
    def results(self) -> dict[str, Any]:
        ref = self.root / "reference"
        rows = []
        for sub, set_name in (("answers", "held-out"), ("answers_fresh", "fresh")):
            for f in sorted((ref / sub).glob("*_summary.json")):
                d = json.loads(f.read_text())
                r = d["results"]
                ac = d.get("answer_config", {})
                rows.append(
                    {
                        "name": d["name"],
                        "label": RUN_LABELS.get(d["name"], d["name"]),
                        "set": set_name,
                        "file": str(f.relative_to(self.root)),
                        "n": r.get("n"),
                        "model": (d.get("llm") or {}).get("model"),
                        "selector": ac.get("llm_rerank", {}).get("llm", {}).get("model")
                        if ac.get("llm_rerank", {}).get("enabled")
                        else None,
                        "metrics": {k: r[k] for k in ANSWER_METRICS if isinstance(r.get(k), dict)},
                        "verdicts": (d.get("judge") or {}).get("verdicts"),
                    }
                )
        order = list(RUN_LABELS)
        rows.sort(key=lambda r: order.index(r["name"]) if r["name"] in order else len(order))
        retrieval = None
        v4 = ref / "v4_summary.json"
        if v4.exists():
            s = json.loads(v4.read_text())["sets"].get("labelled")
            if s:
                retrieval = {
                    "file": str(v4.relative_to(self.root)),
                    "n": s.get("n"),
                    "rows": [
                        {"setup": k, "mrr@10": v.get("mrr@10"), "recall@10": v.get("recall@10")}
                        for k, v in s["results"].items()
                        if isinstance(v, dict) and "mrr@10" in v
                    ],
                }
        mcp = ref / "mcp_retrieval_check.json"
        return {
            "answers": rows,
            "retrieval": retrieval,
            "mcp_check": json.loads(mcp.read_text()) if mcp.exists() else None,
        }


def _verdict(item: dict[str, Any], judge: dict[str, Any]) -> str | None:
    """The judge grades answerable questions only; an unanswerable one is right iff declined."""
    if judge.get("verdict"):
        return judge["verdict"]
    if item.get("answerable") is False:
        return "declined_ok" if item.get("abstained") else "answered_unanswerable"
    return "abstained" if item.get("abstained") else None


def _type_from_id(rid: str) -> str:
    prefix = rid.split(":", 1)[0]
    return {"release": "release_notes"}.get(prefix, prefix)


def _url_from_id(rid: str) -> str | None:
    kind, _, rest = rid.partition(":")
    base = "https://github.com/vllm-project/vllm"
    if kind == "issue" and rest.isdigit():
        return f"{base}/issues/{rest}"
    if kind == "discussion" and rest.isdigit():
        return f"{base}/discussions/{rest}"
    if kind == "release":
        return f"{base}/releases/tag/{rest}"
    return None


# -- HTTP ----------------------------------------------------------------------------------------


def make_handler(app: WebApp, allowed_hosts: set[str] | None) -> type[BaseHTTPRequestHandler]:
    class Handler(BaseHTTPRequestHandler):
        server_version = "vllm-rag"
        protocol_version = "HTTP/1.1"

        def log_message(self, fmt: str, *args: Any) -> None:  # quiet; errors still go to the log
            log.debug("%s " + fmt, self.address_string(), *args)

        # -- helpers
        def _host_ok(self) -> bool:
            # refuse DNS-rebinding requests: a loopback server only answers to loopback names
            return allowed_hosts is None or (self.headers.get("Host") or "") in allowed_hosts

        def _send(self, status: int, body: bytes, ctype: str, extra: dict[str, str] | None = None) -> None:
            self.send_response(status)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("X-Content-Type-Options", "nosniff")
            self.send_header("Cache-Control", "no-store")
            for k, v in (extra or {}).items():
                self.send_header(k, v)
            self.end_headers()
            if self.command != "HEAD":
                self.wfile.write(body)

        def _json(self, data: Any, status: int = 200) -> None:
            self._send(status, json.dumps(data).encode(), "application/json")

        def _error(self, status: int, message: str) -> None:
            self._json({"error": message}, status)

        def _guard(self, fn: Callable[[], None]) -> None:
            if not self._host_ok():
                self._error(HTTPStatus.FORBIDDEN, "unexpected Host header")
                return
            try:
                fn()
            except (BrokenPipeError, ConnectionResetError):
                pass
            except KeyError as e:
                self._error(HTTPStatus.NOT_FOUND, f"not found: {e}")
            except ValueError as e:
                self._error(HTTPStatus.BAD_REQUEST, str(e))

        # -- routes
        def do_GET(self) -> None:  # noqa: N802
            self._guard(self._get)

        def do_HEAD(self) -> None:  # noqa: N802
            self._guard(self._get)

        def do_POST(self) -> None:  # noqa: N802
            self._guard(self._post)

        def _get(self) -> None:
            url = urlparse(self.path)
            qs = {k: v[0] for k, v in parse_qs(url.query).items()}
            if url.path in ("/", "/index.html"):
                self._static("index.html")
            elif url.path.startswith("/static/"):
                self._static(url.path.removeprefix("/static/"))
            elif url.path == "/api/status":
                self._json(app.status())
            elif url.path == "/api/recorded":
                self._json(app.recorded_list(qs.get("run", RECORDED_RUNS[0][0])))
            elif url.path == "/api/recorded/item":
                self._json(app.recorded_item(qs.get("run", RECORDED_RUNS[0][0]), qs["id"]))
            elif url.path == "/api/results":
                self._json(app.results())
            else:
                self._error(HTTPStatus.NOT_FOUND, "not found")

        def _static(self, name: str) -> None:
            # only files that exist directly in static/ (no paths, so no traversal)
            path = STATIC_DIR / name
            if "/" in name or "\\" in name or not path.is_file() or path.suffix not in STATIC_TYPES:
                self._error(HTTPStatus.NOT_FOUND, "not found")
                return
            self._send(200, path.read_bytes(), STATIC_TYPES[path.suffix] + "; charset=utf-8")

        def _post(self) -> None:
            if urlparse(self.path).path != "/api/ask":
                self._error(HTTPStatus.NOT_FOUND, "not found")
                return
            # JSON only: a cross-site form post can't send it without a CORS preflight we never allow
            if (self.headers.get("Content-Type") or "").split(";")[0].strip() != "application/json":
                self._error(HTTPStatus.UNSUPPORTED_MEDIA_TYPE, "send application/json")
                return
            length = int(self.headers.get("Content-Length") or 0)
            if length > MAX_BODY:
                self._error(HTTPStatus.REQUEST_ENTITY_TOO_LARGE, "request too large")
                return
            try:
                body = json.loads(self.rfile.read(length) or b"{}")
            except json.JSONDecodeError as e:
                raise ValueError(f"invalid JSON: {e}") from e
            if not isinstance(body, dict):
                raise ValueError("expected a JSON object")
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream; charset=utf-8")
            self.send_header("Cache-Control", "no-store")
            self.send_header("X-Accel-Buffering", "no")
            self.send_header("Connection", "close")
            self.end_headers()
            self.close_connection = True
            events = app.ask_events(
                str(body.get("question") or ""), body.get("version") or None, bool(body.get("use_llm", True))
            )
            try:
                for chunk in events:
                    self.wfile.write(chunk)
                    self.wfile.flush()
            finally:
                events.close()  # on a disconnect this cancels the answer call

    return Handler


def _allowed_hosts(host: str, port: int) -> set[str] | None:
    if host not in ("127.0.0.1", "localhost", "::1"):
        return None  # bound to a non-loopback address on purpose: accept any Host
    return {f"{h}:{port}" for h in ("127.0.0.1", "localhost", "[::1]")}


def make_server(app: WebApp, host: str = "127.0.0.1", port: int = 8765) -> ThreadingHTTPServer:
    httpd = ThreadingHTTPServer((host, port), make_handler(app, None))
    httpd.daemon_threads = True
    # bind first so port 0 resolves to the real port, then install the Host check
    httpd.RequestHandlerClass = make_handler(app, _allowed_hosts(host, httpd.server_port))
    return httpd


def serve(
    config: Path,
    answer_config: Path | None,
    host: str,
    port: int,
    use_llm: bool,
    open_browser: bool,
    echo: Callable[[str], None] = print,
) -> None:
    import bm25s  # noqa: F401  (quiet its logger, as the MCP server does)

    logging.getLogger("bm25s").setLevel(logging.WARNING)
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    app = WebApp(config, answer_config, use_llm)
    httpd = make_server(app, host, port)
    url = f"http://{host}:{httpd.server_port}/"
    status = app.status()  # loads the index now, so the first question is fast
    if status["index"]["ready"]:
        app.tools.search_sources("vllm serve", None)  # also warms the lazily loaded release view
    else:
        echo(f"warning: {status['index']['error']}")
        echo("The Recorded examples and Results tabs still work; Ask needs the index.")
    llm = status["llm"]
    if llm.get("available") and status["index"]["ready"]:
        retriever, _ = app.answerer  # the answer pipeline has its own retriever: load it now too
        first_release = next(
            (i for i, c in enumerate(retriever.store.chunks) if c["source_type"] == "release_notes"), None
        )
        if first_release is not None:
            retriever.text_of(first_release, "vllm")  # warms its release view (no LLM call)
    echo(
        f"answers: {llm.get('model')} via {llm.get('config')}"
        if llm.get("available")
        else f"answers: off ({llm.get('reason')})"
    )
    # the loaded indexes are millions of long-lived objects: keep them out of the cyclic GC, so a
    # full collection doesn't add a few hundred ms to some request
    gc.collect()
    gc.freeze()
    echo(f"vllm-rag web UI: {url}  (Ctrl+C to stop)")
    if open_browser:
        import webbrowser

        webbrowser.open(url)
    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        echo("\nstopped")
    finally:
        httpd.server_close()
