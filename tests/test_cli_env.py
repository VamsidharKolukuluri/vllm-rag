"""The CLI reads secrets from the gitignored .env without overriding the real environment."""

from vllm_rag.cli import load_dotenv


def test_dotenv_sets_missing_keys_only(tmp_path, monkeypatch):
    env = tmp_path / ".env"
    env.write_text("# secrets\nexport ANTHROPIC_API_KEY='sk-test'\nGITHUB_TOKEN=from-file\n\n")
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    monkeypatch.setenv("GITHUB_TOKEN", "from-shell")
    load_dotenv(env)
    import os

    assert os.environ["ANTHROPIC_API_KEY"] == "sk-test"
    assert os.environ["GITHUB_TOKEN"] == "from-shell"
