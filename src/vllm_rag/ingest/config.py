"""Typed loader for config/corpus.yaml."""

from __future__ import annotations

import hashlib
from datetime import datetime
from pathlib import Path

import yaml
from pydantic import BaseModel, Field


class DocsConfig(BaseModel):
    tags: list[str]
    exclude_globs: list[str] = Field(default_factory=list)
    site_url: str = "https://docs.vllm.ai/en/{version}/"
    min_body_chars: int = 200


class ReleasesConfig(BaseModel):
    include_prereleases: bool = False


class IssuesConfig(BaseModel):
    maintainer_associations: list[str] = Field(default_factory=lambda: ["OWNER", "MEMBER", "COLLABORATOR"])
    codeowners_tag: str | None = None
    exclude_labels: list[str] = Field(default_factory=list)
    page_size: int = 25


class DiscussionsConfig(BaseModel):
    page_size: int = 25


class EvalConfig(BaseModel):
    cutoff_date: datetime


class NoiseConfig(BaseModel):
    traceback_keep_frames: int = 3
    max_code_block_lines: int = 80
    claim_comment_max_chars: int = 400


class PathsConfig(BaseModel):
    repo_dir: Path = Path("data/vllm.git")
    cache_dir: Path = Path("data/cache")
    out_dir: Path = Path("data/corpus")


class CorpusConfig(BaseModel):
    repo: str
    snapshot_date: datetime
    docs: DocsConfig
    releases: ReleasesConfig = Field(default_factory=ReleasesConfig)
    issues: IssuesConfig = Field(default_factory=IssuesConfig)
    discussions: DiscussionsConfig = Field(default_factory=DiscussionsConfig)
    eval: EvalConfig
    noise: NoiseConfig = Field(default_factory=NoiseConfig)
    paths: PathsConfig = Field(default_factory=PathsConfig)
    # sha256 of the raw config file, recorded in the manifest.
    config_sha256: str = ""

    @property
    def owner(self) -> str:
        return self.repo.split("/")[0]

    @property
    def name(self) -> str:
        return self.repo.split("/")[1]


def load_config(path: Path) -> CorpusConfig:
    raw = path.read_bytes()
    cfg = CorpusConfig.model_validate(yaml.safe_load(raw))
    cfg.config_sha256 = hashlib.sha256(raw).hexdigest()
    return cfg
