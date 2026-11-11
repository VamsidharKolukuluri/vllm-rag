from typing import Literal

from pydantic import Field

RunnerType = Literal["generate", "pooling"]
RunnerOption = Literal["auto", RunnerType]


class BaseConfig:
    shared: int = 1
    """Documented on the base class."""


@config
class ModelConfig(BaseConfig):
    """Configuration for the model."""

    model: str = "Qwen/Qwen3-0.6B"
    """Name or path of the model.
    Second line."""
    runner: RunnerOption = "auto"
    """The type of model runner to use."""
    tags: list[str] = Field(default_factory=list)
    """Extra tags."""
    shared: int = 2
