"""Client behaviour against a mocked transport: no network in tests."""

import json

import httpx
import pytest

from vllm_rag.ingest.github_client import GitHubClient, GitHubError, OfflineCacheMiss, ServerError
from vllm_rag.ingest.store import EntityStore, sync_connection


def make_client(tmp_path, handler, **kw):
    sleeps: list[float] = []
    client = GitHubClient(
        tmp_path,
        token="t",
        transport=httpx.MockTransport(handler),
        sleep=sleeps.append,
        clock=lambda: 1000.0,
        **kw,
    )
    return client, sleeps


def test_pagination_follows_link_header(tmp_path):
    def handler(req):
        page = req.url.params.get("page", "1")
        link = '<https://api.github.com/r?page=2>; rel="next"' if page == "1" else ""
        return httpx.Response(200, json=[int(page)], headers={"link": link})

    client, _ = make_client(tmp_path, handler)
    assert list(client.rest_paginate("/r")) == [1, 2]


def test_etag_revalidation_and_offline_replay(tmp_path):
    calls = []

    def handler(req):
        calls.append(req.headers.get("if-none-match"))
        if req.headers.get("if-none-match") == '"v1"':
            return httpx.Response(304)
        return httpx.Response(200, json={"a": 1}, headers={"etag": '"v1"'})

    client, _ = make_client(tmp_path, handler)
    assert client.rest_get("/x")[0] == {"a": 1}
    assert client.rest_get("/x")[0] == {"a": 1}
    assert calls == [None, '"v1"'] and client.stats["not_modified"] == 1

    offline = GitHubClient(tmp_path, offline=True)
    assert offline.rest_get("/x")[0] == {"a": 1}
    with pytest.raises(OfflineCacheMiss):
        offline.rest_get("/never-fetched")


def test_primary_rate_limit_sleeps_until_reset(tmp_path):
    responses = iter(
        [
            httpx.Response(403, headers={"x-ratelimit-remaining": "0", "x-ratelimit-reset": "1060"}),
            httpx.Response(200, json=[1]),
        ]
    )
    client, sleeps = make_client(tmp_path, lambda req: next(responses))
    assert client.rest_get("/x")[0] == [1]
    assert sleeps == [61.0]  # reset - now + 1


def test_secondary_rate_limit_retry_after_and_backoff(tmp_path):
    responses = iter(
        [
            httpx.Response(429, headers={"retry-after": "7"}),
            httpx.Response(403, text="You have exceeded a secondary rate limit"),
            httpx.Response(200, json=[1]),
        ]
    )
    client, sleeps = make_client(tmp_path, lambda req: next(responses))
    client.rest_get("/x")
    assert sleeps == [7.0, 120.0]


def test_genuine_403_raises(tmp_path):
    client, _ = make_client(tmp_path, lambda req: httpx.Response(403, text="Bad credentials"))
    with pytest.raises(GitHubError, match="403"):
        client.rest_get("/x")


def test_low_watermark_waits_proactively(tmp_path):
    def handler(req):
        return httpx.Response(
            200, json=[], headers={"x-ratelimit-remaining": "1", "x-ratelimit-reset": "1010"}
        )

    client, sleeps = make_client(tmp_path, handler)
    client.rest_get("/x")
    assert sleeps == [11.0]


def test_graphql_rate_limited_then_ok_and_tolerated_errors(tmp_path):
    payloads = iter(
        [
            {"errors": [{"type": "RATE_LIMITED", "message": "slow down"}]},
            {"data": {"x": 1}, "errors": [{"type": "NOT_FOUND", "message": "fork deleted"}]},
        ]
    )

    def handler(req):
        return httpx.Response(200, json=next(payloads), headers={"x-ratelimit-reset": "1030"})

    client, sleeps = make_client(tmp_path, handler)
    assert client.graphql("q", {}) == {"x": 1}
    assert sleeps == [31.0]


def test_graphql_fatal_error_raises(tmp_path):
    client, _ = make_client(
        tmp_path, lambda req: httpx.Response(200, json={"errors": [{"type": "INTERNAL", "message": "x"}]})
    )
    with pytest.raises(GitHubError):
        client.graphql("q", {})


def test_server_errors_retry_then_raise(tmp_path):
    client, sleeps = make_client(tmp_path, lambda req: httpx.Response(502))
    with pytest.raises(ServerError):
        client.rest_get("/x")
    assert len(sleeps) == 5


def test_missing_token_message(tmp_path, monkeypatch):
    monkeypatch.delenv("GITHUB_TOKEN", raising=False)
    with pytest.raises(GitHubError, match="GITHUB_TOKEN"):
        GitHubClient(tmp_path)


# ---------------------------------------------------------------- incremental sync

NODES = [
    {"number": n, "updatedAt": f"2025-01-{d:02d}T00:00:00Z"}
    for n, d in [(5, 9), (4, 8), (3, 7), (2, 6), (1, 5)]
]


def graphql_pages(nodes, page_size, fail_first=False):
    """Mock GraphQL server returning `nodes` in pages, honouring first/after."""
    state = {"failed": not fail_first, "firsts": []}

    def handler(req):
        body = json.loads(req.content)
        first, after = body["variables"]["first"], body["variables"]["after"]
        state["firsts"].append(first)
        if not state["failed"]:
            state["failed"] = True
            return httpx.Response(502)
        start = int(after or 0)
        chunk = nodes[start : start + first]
        end = start + len(chunk)
        conn = {"nodes": chunk, "pageInfo": {"hasNextPage": end < len(nodes), "endCursor": str(end)}}
        return httpx.Response(200, json={"data": {"repository": {"items": conn}}})

    return handler, state


def test_sync_full_then_incremental(tmp_path):
    handler, _ = graphql_pages(NODES, 2)
    client, _ = make_client(tmp_path, handler)
    store = EntityStore(tmp_path / "s")
    stats = sync_connection(client, store, "q", {}, ["repository", "items"], 2)
    assert stats["fetched"] == 5 and len(store) == 5
    assert store.watermark == "2025-01-09T00:00:00Z"

    newer = [{"number": 6, "updatedAt": "2025-01-10T00:00:00Z"}, *NODES]
    handler, _ = graphql_pages(newer, 2)
    client, _ = make_client(tmp_path, handler)
    stats = sync_connection(client, store, "q", {}, ["repository", "items"], 2)
    # stops at the first node older than the watermark (node 5 is == watermark, refetched)
    assert stats["fetched"] == 2 and stats["pages"] == 2
    assert store.watermark == "2025-01-10T00:00:00Z"


def test_truncated_sync_does_not_advance_watermark(tmp_path):
    handler, _ = graphql_pages(NODES, 2)
    client, _ = make_client(tmp_path, handler)
    store = EntityStore(tmp_path / "s")
    stats = sync_connection(client, store, "q", {}, ["repository", "items"], 2, max_items=3)
    assert stats["truncated"] == 1 and len(store) == 3 and store.watermark is None


def test_sync_halves_page_size_on_server_error(tmp_path, monkeypatch):
    monkeypatch.setattr("vllm_rag.ingest.github_client.MAX_RETRIES", 0)
    handler, state = graphql_pages(NODES, 10, fail_first=True)
    client, _ = make_client(tmp_path, handler)
    store = EntityStore(tmp_path / "s")
    sync_connection(client, store, "q", {}, ["repository", "items"], 20)
    assert state["firsts"][:2] == [20, 10] and len(store) == 5


def test_store_keeps_fresher_copy(tmp_path):
    store = EntityStore(tmp_path)
    assert store.put({"number": 1, "updatedAt": "2025-01-02T00:00:00Z", "v": "new"})
    assert not store.put({"number": 1, "updatedAt": "2025-01-01T00:00:00Z", "v": "old"})
    assert store.get(1)["v"] == "new"
