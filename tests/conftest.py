from __future__ import annotations

import json
from datetime import UTC, datetime
from pathlib import Path

import pytest

from vllm_rag.ingest.issues import BuildContext
from vllm_rag.ingest.roles import RoleClassifier
from vllm_rag.ingest.versions import VersionDetector

FIXTURES = Path(__file__).parent / "fixtures"
KNOWN_RELEASES = {
    "0.9.1",
    "0.9.2",
    "0.10.0",
    "0.10.1",
    "0.10.1.1",
    "0.10.2",
    "0.11.0",
    "0.28.0",
    "0.30.0",
    "0.31.0",
    "0.32.0",
}


def load_fixture(name: str):
    return json.loads((FIXTURES / name).read_text())


def fake_sha_resolver(sha: str) -> tuple[str | None, str]:
    """Stands in for `git tag --contains` against the clone."""
    return {
        "abc1234def": ("0.10.1", "contained"),
        "487ecf187": ("0.32.0", "after"),
        "1111111aaaaaaa": ("0.10.2", "contained"),
        # shas from the recorded (real) issue nodes in fixtures/recorded/
        "9f07d023d": ("0.31.0", "contained"),
        "db723d245a2ed029c9fdb21e8c51a57fd4980f8a": ("0.30.0", "contained"),
    }.get(sha, (None, "unknown"))


@pytest.fixture
def ctx() -> BuildContext:
    return BuildContext(
        repo="vllm-project/vllm",
        snapshot=datetime(2026, 11, 10, tzinfo=UTC),
        roles=RoleClassifier(["OWNER", "MEMBER", "COLLABORATOR"], {"codeowner-x"}),
        detector=VersionDetector(KNOWN_RELEASES, fake_sha_resolver),
        exclude_labels={"closed-as-slop"},
        commit_release=fake_sha_resolver,
    )
