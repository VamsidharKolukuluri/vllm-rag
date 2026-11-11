from vllm_rag.ingest.engine_args import parse_cli_args, render_engine_args

from .conftest import FIXTURES

ROOT = FIXTURES / "engine_args"


def read(path):
    f = ROOT / path
    return f.read_text() if f.is_file() else None


def render():
    return render_engine_args(read, ["vllm/config/model.py"])


def test_cli_args_are_bound_to_config_fields_in_order():
    sections = parse_cli_args(read("vllm/engine/arg_utils.py"))
    assert [s.name for s in sections] == ["EngineArgs", "AsyncEngineArgs"]
    args = sections[0].args
    assert [a.flags for a in args][:3] == [["--model"], ["--runner", "-r"], ["--tags"]]  # inside `if`
    assert (args[0].group, args[0].config, args[0].field) == ("ModelConfig", "ModelConfig", "model")
    logging = next(a for a in args if a.flags == ["--logging-config"])
    assert (logging.config, logging.field, logging.deprecated) == ("VllmConfig", "logging_config", True)
    assert logging.group == "Other"


def test_render_help_types_defaults_and_choices():
    md, stats = render()
    assert "#### `--model`\n\nName or path of the model.\nSecond line." in md
    assert "- Default: `'Qwen/Qwen3-0.6B'`" in md and "- Config: `ModelConfig.model`" in md
    # nested Literal aliases are expanded
    assert "- Possible choices: `'auto'`, `'generate'`, `'pooling'`" in md
    assert "#### `--runner`, `-r`" in md
    assert "- Default: `[]`" in md  # Field(default_factory=list)
    assert "Configuration for the model." in md  # group description from class docstring
    # module-level string constant (implicitly concatenated) used as help
    assert "--old-flag is deprecated and has no effect." in md
    # docstring inherited from a base class when the override has none
    assert "#### `--shared`\n\nDocumented on the base class." in md and "- Default: `2`" in md
    assert "## AsyncEngineArgs" in md and "Enable logging requests." in md
    assert stats["flags"] == 8
    assert stats["unresolved_fields"] == ["ModelConfig.no_such_field", "VllmConfig.logging_config"]


def test_missing_arg_utils_raises():
    import pytest

    with pytest.raises(FileNotFoundError):
        render_engine_args(lambda p: None, [])
