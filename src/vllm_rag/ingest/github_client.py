"""GitHub REST + GraphQL client with rate-limit handling and an on-disk response cache.

REST GETs are cached verbatim (body + ETag + Link header) under `cache_dir/http/`.
Re-requests send `If-None-Match`; a 304 does not count against the primary rate limit,
so reruns are cheap. In offline mode every REST GET is served from that cache or fails.

GraphQL has no ETags, so it is not cached here. The issue/discussion fetchers persist
each returned node verbatim in an entity store instead (see `store.py`), and fetch
incrementally by `updatedAt`.

Rate limits (https://docs.github.com/en/rest/using-the-rest-api/rate-limits-for-the-rest-api):
- primary: `x-ratelimit-remaining == 0` -> sleep until `x-ratelimit-reset`
- secondary: `retry-after` header -> sleep that long; otherwise exponential backoff
  starting at 60 s, as GitHub recommends
- GraphQL `RATE_LIMITED` errors arrive with HTTP 200 and are handled the same way
"""

from __future__ import annotations

import hashlib
import json
import logging
import os
import re
import time
from collections.abc import Callable, Iterator
from pathlib import Path
from typing import Any
from urllib.parse import urlencode

import httpx

log = logging.getLogger(__name__)

API = "https://api.github.com"
LOW_WATERMARK = 2  # proactively wait for reset when this few requests remain
MAX_RETRIES = 5
MAX_RATE_LIMIT_WAITS = 20
# GraphQL errors that should not abort a page: e.g. a closing PR in a since-deleted fork.
TOLERATED_GRAPHQL_ERRORS = {"NOT_FOUND", "FORBIDDEN"}


class GitHubError(RuntimeError):
    pass


class ServerError(GitHubError):
    """5xx after retries. For GraphQL this usually means the query was too expensive."""


class OfflineCacheMiss(GitHubError):
    pass


class GitHubClient:
    def __init__(
        self,
        cache_dir: Path,
        token: str | None = None,
        offline: bool = False,
        transport: httpx.BaseTransport | None = None,
        sleep: Callable[[float], None] = time.sleep,
        clock: Callable[[], float] = time.time,
    ) -> None:
        self.offline = offline
        self.http_cache = cache_dir / "http"
        self._sleep = sleep
        self._clock = clock
        self.stats = {"requests": 0, "not_modified": 0, "cache_hits": 0, "rate_limit_sleeps": 0}
        token = token if token is not None else os.environ.get("GITHUB_TOKEN")
        if not token and not offline:
            raise GitHubError(
                "GITHUB_TOKEN is not set. Export a token (public_repo read access is enough), "
                "or pass --offline to build from the existing cache."
            )
        headers = {
            "Accept": "application/vnd.github+json",
            "X-GitHub-Api-Version": "2022-11-28",
            "User-Agent": "vllm-rag-ingest",
        }
        if token:
            headers["Authorization"] = f"Bearer {token}"
        self._http = httpx.Client(
            base_url=API, headers=headers, timeout=httpx.Timeout(60.0), transport=transport
        )

    def close(self) -> None:
        self._http.close()

    # ------------------------------------------------------------------ REST

    def rest_get(self, path: str, params: dict[str, Any] | None = None) -> tuple[Any, str | None]:
        """GET with ETag revalidation. Returns (json_body, link_header)."""
        url = path if path.startswith("http") else f"{API}{path}"
        if params:
            url = f"{url}?{urlencode(sorted(params.items()))}"
        cache_file = self.http_cache / f"{hashlib.sha256(url.encode()).hexdigest()}.json"
        cached = json.loads(cache_file.read_text()) if cache_file.exists() else None

        if self.offline:
            if cached is None:
                raise OfflineCacheMiss(f"offline and not cached: {url}")
            self.stats["cache_hits"] += 1
            return cached["body"], cached.get("link")

        headers = {"If-None-Match": cached["etag"]} if cached and cached.get("etag") else {}
        resp = self._send("GET", url, headers=headers)
        if resp.status_code == 304 and cached is not None:
            self.stats["not_modified"] += 1
            return cached["body"], cached.get("link")
        self._raise_for_status(resp)
        body = resp.json()
        entry = {
            "url": url,
            "etag": resp.headers.get("etag"),
            "link": resp.headers.get("link"),
            "body": body,
        }
        cache_file.parent.mkdir(parents=True, exist_ok=True)
        tmp = cache_file.with_suffix(".tmp")
        tmp.write_text(json.dumps(entry, ensure_ascii=False))
        tmp.replace(cache_file)
        return body, entry["link"]

    def rest_paginate(self, path: str, params: dict[str, Any] | None = None) -> Iterator[Any]:
        """Follow `Link: rel="next"` across pages, yielding list items."""
        params = {"per_page": 100, **(params or {})}
        body, link = self.rest_get(path, params)
        while True:
            yield from body
            nxt = _next_link(link)
            if not nxt:
                return
            body, link = self.rest_get(nxt)

    # --------------------------------------------------------------- GraphQL

    def graphql(self, query: str, variables: dict[str, Any]) -> dict[str, Any]:
        if self.offline:
            raise OfflineCacheMiss("GraphQL requests are not available offline")
        for _ in range(MAX_RATE_LIMIT_WAITS):
            resp = self._send("POST", f"{API}/graphql", json={"query": query, "variables": variables})
            self._raise_for_status(resp)
            payload = resp.json()
            errors = payload.get("errors") or []
            if any(e.get("type") == "RATE_LIMITED" for e in errors):
                self._wait(self._primary_reset_wait(resp) or 60.0, "GraphQL RATE_LIMITED")
                continue
            fatal = [e for e in errors if e.get("type") not in TOLERATED_GRAPHQL_ERRORS]
            if fatal or payload.get("data") is None:
                raise GitHubError(f"GraphQL errors: {json.dumps(errors)[:1000]}")
            for e in errors:
                log.warning("tolerated GraphQL error %s: %s", e.get("type"), e.get("message"))
            rl = payload["data"].get("rateLimit")
            if rl:
                log.debug("graphql cost=%s remaining=%s", rl.get("cost"), rl.get("remaining"))
            return payload["data"]
        raise GitHubError("GraphQL rate limit: gave up after repeated waits")

    # ------------------------------------------------------------- transport

    def _send(self, method: str, url: str, **kwargs: Any) -> httpx.Response:
        attempt = 0
        rate_waits = 0
        while True:
            try:
                resp = self._http.request(method, url, **kwargs)
            except httpx.TransportError as exc:
                if attempt >= MAX_RETRIES:
                    raise GitHubError(f"{method} {url}: {exc}") from exc
                self._wait(2.0**attempt, f"transport error: {exc}")
                attempt += 1
                continue
            self.stats["requests"] += 1

            if resp.status_code in (403, 429):
                wait = self._rate_limit_wait(resp, rate_waits)
                if wait is not None and rate_waits < MAX_RATE_LIMIT_WAITS:
                    rate_waits += 1
                    self._wait(wait, f"rate limited ({resp.status_code})")
                    continue
                return resp  # a genuine 403 (bad token, no access): surface it
            if resp.status_code >= 500:
                if attempt >= MAX_RETRIES:
                    raise ServerError(f"{method} {url}: HTTP {resp.status_code}")
                self._wait(2.0**attempt, f"HTTP {resp.status_code}")
                attempt += 1
                continue

            remaining = resp.headers.get("x-ratelimit-remaining")
            if remaining is not None and int(remaining) <= LOW_WATERMARK:
                wait = self._primary_reset_wait(resp)
                if wait:
                    self._wait(wait, f"only {remaining} requests left in window")
            return resp

    def _rate_limit_wait(self, resp: httpx.Response, prior_waits: int) -> float | None:
        if "retry-after" in resp.headers:
            return float(resp.headers["retry-after"])
        if resp.headers.get("x-ratelimit-remaining") == "0":
            return self._primary_reset_wait(resp) or 60.0
        if "secondary rate limit" in resp.text.lower():
            return 60.0 * (2**prior_waits)
        return None

    def _primary_reset_wait(self, resp: httpx.Response) -> float | None:
        reset = resp.headers.get("x-ratelimit-reset")
        if reset is None:
            return None
        return max(float(reset) - self._clock(), 0.0) + 1.0

    def _wait(self, seconds: float, reason: str) -> None:
        self.stats["rate_limit_sleeps"] += 1
        log.warning("sleeping %.0fs: %s", seconds, reason)
        self._sleep(seconds)

    @staticmethod
    def _raise_for_status(resp: httpx.Response) -> None:
        if resp.status_code >= 400:
            raise GitHubError(f"HTTP {resp.status_code} for {resp.request.url}: {resp.text[:500]}")


_LINK_NEXT = re.compile(r'<([^>]+)>;\s*rel="next"')


def _next_link(link: str | None) -> str | None:
    if not link:
        return None
    m = _LINK_NEXT.search(link)
    return m.group(1) if m else None
