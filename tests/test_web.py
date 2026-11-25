"""Web UI server: endpoints over a real HTTP socket, with a stub retriever and a fake streaming
LLM (no index, no network, no model calls)."""

from __future__ import annotations

import http.client
import json
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path
from types import SimpleNamespace

import pytest

from vllm_rag.llm import LLMRequest, LLMResponse
from vllm_rag.mcp_server import VllmRagTools
from vllm_rag.web.app import Cancelled, WebApp, make_server

from .test_mcp_server import StubRetriever

REPO = Path(__file__).resolve().parents[1]


class StreamingLLM:
    """Streams its reply in pieces through on_text, like the Claude backend on a cache miss."""

    def __init__(self, text: str = "Upgrade to **v0.31.0**, which fixes it [2][3].", fail: bool = False):
        self.text, self.fail = text, fail
        self.requests: list[LLMRequest] = []

    def identity(self):
        return {"backend": "fake", "model": "fake-answerer"}

    def complete(self, req, on_text=None):
        self.requests.append(req)
        if self.fail:
            raise RuntimeError("API down")
        if on_text is not None:
            for i in range(0, len(self.text), 8):
                on_text(self.text[i : i + 8])
        return LLMResponse(text=self.text, model="fake-answerer", stop_reason="end_turn")


def answer_retriever() -> StubRetriever:
    r = StubRetriever()
    r.cfg.answer.prompt = "versioned"
    r.cfg.answer.llm = SimpleNamespace(max_tokens=100)
    r.last_selection = r.last_rewrite = None
    return r


@pytest.fixture
def corpus(tmp_path):
    (tmp_path / "manifest.json").write_text(
        json.dumps({"repo": "vllm-project/vllm", "snapshot_date": "2026-11-10T00:00:00Z", "files": {}})
    )
    return tmp_path


def serve(app: WebApp):
    httpd = make_server(app, "127.0.0.1", 0)
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    return httpd, f"http://127.0.0.1:{httpd.server_port}"


@pytest.fixture
def server(corpus):
    servers = []

    def start(**kw):
        kw.setdefault("tools", VllmRagTools(StubRetriever(), corpus))
        kw.setdefault("use_llm", False)
        app = WebApp(root=REPO, **kw)
        httpd, base = serve(app)
        servers.append(httpd)
        return app, base

    yield start
    for httpd in servers:
        httpd.shutdown()
        httpd.server_close()


def get(url: str, headers: dict | None = None):
    with urllib.request.urlopen(urllib.request.Request(url, headers=headers or {})) as r:
        return r.status, r.headers.get("Content-Type"), r.read()


def ask(base: str, payload: dict) -> list[tuple[str, dict]]:
    req = urllib.request.Request(
        f"{base}/api/ask", data=json.dumps(payload).encode(), headers={"Content-Type": "application/json"}
    )
    with urllib.request.urlopen(req) as r:
        assert r.headers.get("Content-Type").startswith("text/event-stream")
        raw = r.read().decode()
    events = []
    for block in raw.strip().split("\n\n"):
        if block.startswith(":"):  # keep-alive comment
            continue
        lines = dict(line.split(": ", 1) for line in block.split("\n"))
        events.append((lines["event"], json.loads(lines["data"])))
    return events


# -- pages and status --------------------------------------------------------------------------


def test_serves_the_page_and_static_files(server):
    _, base = server()
    status, ctype, body = get(base + "/")
    assert status == 200 and ctype.startswith("text/html") and b"/static/app.js" in body
    for name, kind in (
        ("app.js", "text/javascript"),
        ("style.css", "text/css"),
        ("icon.svg", "image/svg+xml"),
    ):
        status, ctype, _ = get(f"{base}/static/{name}")
        assert status == 200 and ctype.startswith(kind)
    # the page loads nothing from outside the server (works offline)
    assert b"http://" not in body and b"https://" not in body


@pytest.mark.parametrize("path", ["/static/../app.py", "/static/%2e%2e/app.py", "/static/nope.js", "/nope"])
def test_unknown_or_traversal_paths_are_404(server, path):
    _, base = server()
    with pytest.raises(urllib.error.HTTPError) as e:
        get(base + path)
    assert e.value.code == 404


def test_status_reports_index_versions_and_llm(server):
    _, base = server()
    s = json.loads(get(base + "/api/status")[2])
    assert s["index"]["ready"] is True
    assert s["docs_versions"] == ["0.30.0", "0.29.0"]
    assert s["release_versions"] == ["0.31.0"]
    assert s["corpus"]["snapshot_date"] == "2026-11-10T00:00:00Z"
    assert s["llm"]["available"] is False and "--no-llm" in s["llm"]["reason"]
    assert {r["name"] for r in s["recorded"]} == {"ans_claude_bullets", "fresh_claude_bullets"}


def test_llm_status_needs_an_api_key(monkeypatch, corpus):
    monkeypatch.chdir(REPO)
    monkeypatch.setattr("vllm_rag.web.app.find_spec", lambda name: object())  # extra "installed"
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    app = WebApp(root=REPO, tools=VllmRagTools(StubRetriever(), corpus))
    s = app.llm_status()
    assert s["available"] is False and "ANTHROPIC_API_KEY" in s["reason"]
    assert s["model"] == "claude-opus-5-5" and s["selector"] == "claude-haiku-5-5"
    monkeypatch.setenv("ANTHROPIC_API_KEY", "test-not-a-key")
    assert app.llm_status()["available"] is True
    monkeypatch.setattr("vllm_rag.web.app.find_spec", lambda name: None)
    assert "uv sync --extra claude" in app.llm_status()["reason"]


def test_missing_index_is_reported_not_raised(corpus):
    class NoIndex:
        @property
        def tools(self):
            raise RuntimeError("no index at data/index; build it first")

    app = WebApp(root=REPO, use_llm=False)
    app._lazy = NoIndex()
    s = app.status()
    assert s["index"] == {"ready": False, "error": "no index at data/index; build it first"}
    events = [e for e, _ in map(_parse, app.ask_events("why?"))]
    assert events == ["error", "done"]


def _parse(chunk: bytes) -> tuple[str, dict]:
    ev, data = chunk.decode().strip().split("\n")
    return ev.removeprefix("event: "), json.loads(data.removeprefix("data: "))


# -- ask ------------------------------------------------------------------------------------------


def test_retrieval_only_streams_sources_then_done(server):
    _, base = server()
    events = ask(base, {"question": "OOM at startup", "version": "v0.29.0", "use_llm": True})
    assert [e for e, _ in events] == ["sources", "done"]  # no LLM configured: no answer events
    src = events[0][1]
    assert src["stage"] == "retrieved" and src["llm"] is False
    assert src["version"] == "0.29.0" and "docs filtered to 0.29.0" in src["version_note"]
    by_id = {s["id"]: s for s in src["sources"]}
    assert [s["group"] for s in src["sources"]] == ["docs", "threads", "release_notes"]
    issue = by_id["issue:100"]
    assert issue["fixed_in"] == ["0.31.0"] and issue["fix_status"] == "upgrade"  # fix newer than 0.29.0
    assert issue["kind"] == "GitHub issue" and issue["url"].endswith("/issues/100")
    assert by_id["docs:serving.md@aaa"]["version_span"] == "0.29.0–0.30.0"
    assert events[-1][1]["timings"]["sources_ms"] is not None
    assert events[-1][1]["timings"]["first_token_ms"] is None


def test_fix_status_included_when_the_user_already_has_the_fix(server):
    _, base = server()
    src = ask(base, {"question": "OOM at startup", "version": "0.32.0"})[0][1]
    assert {s["id"]: s for s in src["sources"]}["issue:100"]["fix_status"] == "included"


def test_answer_streams_tokens_after_the_sources(server):
    llm = StreamingLLM()
    _, base = server(answerer=(answer_retriever(), llm))
    events = ask(base, {"question": "OOM at startup", "version": "0.29.0"})
    names = [e for e, _ in events]
    # fast retrieval first, then the sources the answer uses, then tokens, then the parsed answer
    assert names[:2] == ["sources", "sources"] and names[-2:] == ["answer", "done"]
    assert [d["stage"] for e, d in events if e == "sources"] == ["retrieved", "selected"]
    tokens = [d["text"] for e, d in events if e == "token"]
    assert len(tokens) > 1 and "".join(tokens) == llm.text
    answer = events[-2][1]
    assert answer["abstained"] is False and answer["citations"] == [2, 3]
    assert [s["cited"] for s in answer["sources"]] == [False, True, True]
    assert answer["llm"]["model"] == "fake-answerer"
    timings = events[-1][1]["timings"]
    assert timings["sources_ms"] <= timings["selected_ms"] <= timings["first_token_ms"] <= timings["total_ms"]
    assert "User's vLLM version: 0.29.0" in llm.requests[0].user  # the same prompt as the CLI


def test_answer_can_be_switched_off_per_request(server):
    llm = StreamingLLM()
    _, base = server(answerer=(answer_retriever(), llm))
    assert [e for e, _ in ask(base, {"question": "OOM", "use_llm": False})] == ["sources", "done"]
    assert llm.requests == []


def test_declined_answer(server):
    llm = StreamingLLM("INSUFFICIENT_CONTEXT: none of the sources cover the docs site's speed.")
    _, base = server(answerer=(answer_retriever(), llm))
    answer = dict(ask(base, {"question": "docs site is slow"}))["answer"]
    assert answer["abstained"] is True and answer["citations"] == []


def test_llm_failure_keeps_the_sources(server):
    _, base = server(answerer=(answer_retriever(), StreamingLLM(fail=True)))
    events = ask(base, {"question": "OOM at startup"})
    assert [e for e, _ in events] == ["sources", "sources", "error", "done"]
    assert "API down" in events[2][1]["message"]


def test_empty_question_is_an_error_event(server):
    _, base = server()
    events = ask(base, {"question": "   "})
    assert [e for e, _ in events] == ["error", "done"] and "empty" in events[0][1]["message"]


def test_ask_requires_json(server):
    _, base = server()
    req = urllib.request.Request(f"{base}/api/ask", data=b"question=x", method="POST")
    req.add_header("Content-Type", "application/x-www-form-urlencoded")
    with pytest.raises(urllib.error.HTTPError) as e:
        urllib.request.urlopen(req)
    assert e.value.code == 415


def test_rejects_foreign_host_header(server):
    _, base = server()
    with pytest.raises(urllib.error.HTTPError) as e:
        get(base + "/api/status", headers={"Host": "attacker.example:80"})
    assert e.value.code == 403
    port = base.rsplit(":", 1)[1]
    assert get(base + "/api/status", headers={"Host": f"localhost:{port}"})[0] == 200


# -- recorded examples and results ----------------------------------------------------------------


@pytest.fixture
def recorded(tmp_path, monkeypatch):
    """A tiny eval dir laid out like data/eval after scripts/reproduce.sh."""
    eval_dir = tmp_path / "eval"
    run = eval_dir / "answers" / "repro_ans_claude_bullets"  # the replayed run is found too
    run.mkdir(parents=True)
    (eval_dir / "labelled.jsonl").write_text(
        json.dumps(
            {
                "id": "labelled:issue:200",
                "query": "[Bug]: OOM on start\n\nvllm 0.29.0, it crashes",
                "answer": "Fixed in v0.31.0.",
                "version": "0.29.0",
            }
        )
        + "\n"
    )
    (run / "per_item.jsonl").write_text(
        json.dumps(
            {
                "id": "labelled:issue:200",
                "answer": "Upgrade to v0.31.0 [2].",
                "abstained": False,
                "answerable": True,
                "citations": [2],
                "version": "0.29.0",
                "sources": ["docs:serving.md@aaa", "issue:100", "release:v0.31.0"],
                "llm": {"model": "claude-opus-5-5"},
                "selection": {"model": "claude-haiku-5-5"},
            }
        )
        + "\n"
    )
    (run / "judge.jsonl").write_text(
        json.dumps(
            {
                "id": "labelled:issue:200",
                "verdict": "correct",
                "reason": "VERDICT: correct\nREASON: same fix.",
                "llm": {"model": "claude-sonnet-5-5"},
            }
        )
        + "\n"
    )
    monkeypatch.setattr(
        WebApp, "_eval_dir", lambda self, cfg: eval_dir if "fresh" not in str(cfg) else tmp_path / "none"
    )
    return eval_dir


def test_recorded_list_and_item(server, recorded):
    _, base = server()
    status = json.loads(get(base + "/api/status")[2])
    assert {r["name"]: r["available"] for r in status["recorded"]} == {
        "ans_claude_bullets": True,
        "fresh_claude_bullets": False,
    }
    listing = json.loads(get(base + "/api/recorded?run=ans_claude_bullets")[2])
    assert listing["available"] is True
    assert listing["items"] == [
        {
            "id": "labelled:issue:200",
            "title": "[Bug]: OOM on start",
            "version": "0.29.0",
            "answerable": True,
            "abstained": False,
            "verdict": "correct",
        }
    ]
    item = json.loads(get(base + "/api/recorded/item?run=ans_claude_bullets&id=labelled:issue:200")[2])
    assert item["issue_url"] == "https://github.com/vllm-project/vllm/issues/200"
    assert item["answer"]["text"] == "Upgrade to v0.31.0 [2]." and item["gold_answer"] == "Fixed in v0.31.0."
    assert item["judge"]["verdict"] == "correct" and item["judge"]["model"] == "claude-sonnet-5-5"
    assert item["verdict"] == "correct"
    srcs = item["sources"]
    assert [s["group"] for s in srcs] == ["docs", "threads", "release_notes"]
    assert (
        srcs[1]["cited"] is True and srcs[1]["fix_status"] == "upgrade" and srcs[1]["title"] == "OOM on start"
    )
    missing = json.loads(get(base + "/api/recorded?run=fresh_claude_bullets")[2])
    assert missing == {"name": "fresh_claude_bullets", "available": False}


def test_recorded_unknown_item_and_run(server, recorded):
    _, base = server()
    with pytest.raises(urllib.error.HTTPError) as e:
        get(base + "/api/recorded/item?run=ans_claude_bullets&id=labelled:issue:999")
    assert e.value.code == 404
    with pytest.raises(urllib.error.HTTPError) as e:
        get(base + "/api/recorded?run=nope")
    assert e.value.code == 400


def test_results_come_from_the_committed_summaries(server):
    _, base = server()
    res = json.loads(get(base + "/api/results")[2])
    rows = {r["name"]: r for r in res["answers"]}
    committed = sorted(p.name for p in (REPO / "reference").glob("answers*/*_summary.json"))
    assert sorted(Path(r["file"]).name for r in res["answers"]) == committed
    for name, row in rows.items():
        ref = json.loads((REPO / row["file"]).read_text())["results"]
        assert row["metrics"]["judge_score"] == ref["judge_score"], name
    assert rows["ans_claude_bullets"]["selector"] == "claude-haiku-5-5"
    assert rows["ans_dedupe"]["selector"] is None
    v4 = json.loads((REPO / "reference/v4_summary.json").read_text())["sets"]["labelled"]["results"]
    got = {r["setup"]: r["mrr@10"] for r in res["retrieval"]["rows"]}
    assert got["bm25|per_source+version"] == v4["bm25|per_source+version"]["mrr@10"]


class SlowLLM(StreamingLLM):
    """Streams 'tok ' every 10 ms for a long time; records whether it was cancelled."""

    def __init__(self):
        super().__init__()
        self.cancelled = threading.Event()

    def complete(self, req, on_text=None):
        try:
            for _ in range(1000):
                on_text("tok ")
                time.sleep(0.01)
        except Cancelled:
            self.cancelled.set()
            raise
        return LLMResponse(text="tok", model="fake-answerer", stop_reason="end_turn")


def test_closing_the_event_stream_cancels_the_answer(corpus):
    llm = SlowLLM()
    app = WebApp(root=REPO, tools=VllmRagTools(StubRetriever(), corpus), answerer=(answer_retriever(), llm))
    events = app.ask_events("OOM at startup")
    for chunk in events:
        if chunk.startswith(b"event: token"):
            break
    events.close()
    assert llm.cancelled.wait(2)


def test_a_disconnected_page_cancels_the_answer(server):
    llm = SlowLLM()
    _, base = server(answerer=(answer_retriever(), llm))
    conn = http.client.HTTPConnection(base.removeprefix("http://"))
    conn.request("POST", "/api/ask", json.dumps({"question": "OOM"}), {"Content-Type": "application/json"})
    resp = conn.getresponse()
    while b"event: token" not in resp.readline():
        pass
    resp.close()
    conn.close()  # the browser tab went away mid-answer
    assert llm.cancelled.wait(3)


def test_unanswerable_items_get_a_decline_verdict():
    from vllm_rag.web.app import _verdict

    assert _verdict({"answerable": False, "abstained": True}, {}) == "declined_ok"
    assert _verdict({"answerable": False, "abstained": False}, {}) == "answered_unanswerable"
    assert _verdict({"answerable": True, "abstained": True}, {}) == "abstained"
    assert _verdict({"answerable": True, "abstained": False}, {"verdict": "partial"}) == "partial"
