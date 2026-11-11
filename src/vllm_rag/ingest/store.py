"""Entity store for raw GraphQL nodes + incremental sync over an `updatedAt`-ordered connection.

Each issue/discussion node is stored verbatim as `<root>/<number>.json`. The build step
reads only from this store, so `--offline` rebuilds need no network.

Incremental strategy: walk the connection newest-`updatedAt` first and stop once a node is
older than the watermark from the last *complete* crawl. A crawl truncated by `--max-*`
never advances the watermark, so a partial (slice) run can't hide older updates from
the next full run.
"""

from __future__ import annotations

import json
import logging
from collections.abc import Callable, Iterator
from pathlib import Path
from typing import Any

from .github_client import GitHubClient, ServerError
from .schema import parse_dt, to_iso

log = logging.getLogger(__name__)

MIN_PAGE_SIZE = 5


class EntityStore:
    def __init__(self, root: Path) -> None:
        self.root = root
        self.state_file = root / "_state.json"

    def get(self, number: int) -> dict[str, Any] | None:
        f = self.root / f"{number}.json"
        return json.loads(f.read_text()) if f.exists() else None

    def put(self, node: dict[str, Any]) -> bool:
        """Store a node unless the cached copy is at least as fresh. Returns True if written."""
        existing = self.get(node["number"])
        if existing and parse_dt(existing["updatedAt"]) > parse_dt(node["updatedAt"]):
            return False
        self.root.mkdir(parents=True, exist_ok=True)
        f = self.root / f"{node['number']}.json"
        tmp = f.with_suffix(".tmp")
        tmp.write_text(json.dumps(node, ensure_ascii=False, sort_keys=True))
        tmp.replace(f)
        return True

    def __iter__(self) -> Iterator[dict[str, Any]]:
        if not self.root.exists():
            return
        files = sorted((p for p in self.root.glob("*.json") if p.stem.isdigit()), key=lambda p: int(p.stem))
        for p in files:
            yield json.loads(p.read_text())

    def __len__(self) -> int:
        return sum(1 for p in self.root.glob("*.json") if p.stem.isdigit()) if self.root.exists() else 0

    @property
    def watermark(self) -> str | None:
        if not self.state_file.exists():
            return None
        return json.loads(self.state_file.read_text()).get("complete_through_updated_at")

    def set_watermark(self, iso: str) -> None:
        self.root.mkdir(parents=True, exist_ok=True)
        self.state_file.write_text(json.dumps({"complete_through_updated_at": iso}))


def sync_connection(
    client: GitHubClient,
    store: EntityStore,
    query: str,
    variables: dict[str, Any],
    connection_path: list[str],
    page_size: int,
    max_items: int | None = None,
    complete_node: Callable[[dict[str, Any]], dict[str, Any]] | None = None,
) -> dict[str, int]:
    """Fetch new/updated nodes from a GraphQL connection into `store`.

    `query` must accept `$first`, `$after` and order by UPDATED_AT DESC.
    """
    watermark = store.watermark
    stats = {"fetched": 0, "written": 0, "pages": 0}
    after: str | None = None
    newest_seen: str | None = None
    truncated = False

    while True:
        try:
            data = client.graphql(query, {**variables, "first": page_size, "after": after})
        except ServerError:
            if page_size <= MIN_PAGE_SIZE:
                raise
            page_size = max(MIN_PAGE_SIZE, page_size // 2)
            log.warning("GraphQL server error; retrying page with first=%d", page_size)
            continue
        stats["pages"] += 1
        conn = data
        for key in connection_path:
            conn = conn[key]

        reached_watermark = False
        for node in conn["nodes"]:
            if node is None:
                continue
            if watermark and parse_dt(node["updatedAt"]) < parse_dt(watermark):
                reached_watermark = True
                break
            if newest_seen is None or parse_dt(node["updatedAt"]) > parse_dt(newest_seen):
                newest_seen = node["updatedAt"]
            if complete_node:
                node = complete_node(node)
            stats["fetched"] += 1
            stats["written"] += store.put(node)
            if max_items is not None and stats["fetched"] >= max_items:
                truncated = True
                break

        log.info(
            "page %d: %d fetched so far (%d written)", stats["pages"], stats["fetched"], stats["written"]
        )
        if truncated or reached_watermark or not conn["pageInfo"]["hasNextPage"]:
            break
        after = conn["pageInfo"]["endCursor"]

    if not truncated and newest_seen is not None:
        store.set_watermark(to_iso(parse_dt(newest_seen)))
    stats["truncated"] = int(truncated)
    return stats


def paginate_nested(
    client: GitHubClient,
    node_id: str,
    typename: str,
    field: str,
    selection: str,
    first_page: dict[str, Any],
) -> dict[str, Any]:
    """Fetch the remaining pages of a nested connection (e.g. >100 comments on an issue)."""
    nodes = list(first_page["nodes"])
    page_info = first_page["pageInfo"]
    query = f"""
    query($id: ID!, $after: String) {{
      node(id: $id) {{
        ... on {typename} {{
          {field}(first: 100, after: $after) {{
            pageInfo {{ hasNextPage endCursor }}
            nodes {{ {selection} }}
          }}
        }}
      }}
    }}"""
    while page_info["hasNextPage"]:
        data = client.graphql(query, {"id": node_id, "after": page_info["endCursor"]})
        conn = data["node"][field]
        nodes.extend(conn["nodes"])
        page_info = conn["pageInfo"]
    return {**first_page, "nodes": nodes, "pageInfo": {"hasNextPage": False, "endCursor": None}}
