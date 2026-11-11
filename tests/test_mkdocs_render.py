import shutil
from datetime import UTC, datetime

from vllm_rag.ingest.docs import build_docs_records, excluded
from vllm_rag.ingest.mkdocs_render import (
    VERSION_TOKEN,
    flatten_blocks,
    page_url,
    render_page,
    select_snippet,
    snippet_paths,
)

from .conftest import FIXTURES

ROOT = FIXTURES / "docs_tree"
SITE = "https://docs.vllm.ai/en/{version}/"


def read(path):
    f = ROOT / path
    return f.read_text() if f.is_file() else None


def render_install():
    return render_page(read("docs/getting_started/install.md"), "getting_started/install.md", read, SITE)


def test_snippet_sections_and_line_ranges():
    src = "a\n# --8<-- [start:x]\nkeep\n# --8<-- [end:x]\nb\nc"
    assert select_snippet(src, "x") == "keep"
    assert select_snippet(src, "5:6") == "b\nc"
    assert select_snippet(src, "") == "a\nkeep\nb\nc"  # markers stripped


def test_render_resolves_includes_admonitions_tabs():
    res = render_install()
    body = res.body
    assert res.title == "Installation"
    assert "Install with `pip install vllm`." in body  # tab -> section include
    assert "SHOULD NOT APPEAR" not in body  # other section excluded
    assert "class SamplingParams" in body and "SECRET_NOT_INCLUDED" not in body
    assert "**pip:**" in body and "**Docker:**" in body
    assert "**Warning: Shared memory**" in body and "**Tip:**" in body and "**Note:**" in body
    assert "**Code: Sampling params**" in body
    for leftover in ('--8<-- "docs', "===", "!!!", "???", "{ align", "{ #install }", "<div", "hide:"):
        assert leftover not in body, leftover
    assert '--8<-- "this/is/escaped.md"' in body  # escaped snippet is literal text
    # code fence inside nested admonition is dedented to column 0
    assert "\n```bash\ndocker run --ipc=host" in body


def test_render_links():
    body = render_install().body
    assert f"(https://docs.vllm.ai/en/{VERSION_TOKEN}/features/quantization/#fp8)" in body
    assert f"(https://github.com/vllm-project/vllm/blob/{VERSION_TOKEN}/vllm/sampling.py)" in body
    assert "(https://github.com/vllm-project/vllm/pull/1234)" in body
    assert "engine arguments as well" in body and "vllm.LLM" in body  # autorefs flattened
    assert "logo.png" not in body


def test_missing_and_generated_includes_are_reported():
    res = render_install()
    assert res.missing_includes == ["docs/missing_partial.inc.md"]
    assert res.generated_omitted == ["engine-args"]
    assert "_[Build-time generated content omitted: engine-args]_" in res.body
    assert set(res.includes) == {"docs/getting_started/install.inc.md", "vllm/sampling.py"}


def test_snippet_paths_for_export():
    text = read("docs/getting_started/install.md")
    assert snippet_paths(text) == {
        "docs/getting_started/install.inc.md",
        "vllm/sampling.py",
        "docs/missing_partial.inc.md",
    }


def test_flatten_ignores_markers_inside_fences():
    text = '```\n!!! note\n    not an admonition\n=== "x"\n```'
    assert flatten_blocks(text) == text


def test_html_and_script_stripped_from_homepage():
    res = render_page(read("docs/README.md"), "README.md", read, SITE)
    assert "<script" not in res.body and "buttons.js" not in res.body and "<strong>" not in res.body
    assert "Easy, fast, and cheap LLM serving." in res.body


def test_page_url():
    assert page_url("README.md", SITE) == f"https://docs.vllm.ai/en/{VERSION_TOKEN}/"
    assert page_url("features/README.md", SITE).endswith("/features/")
    assert page_url("features/lora.md", SITE).endswith("/features/lora/")


def test_excluded_globs():
    globs = ["docs/api/**", "docs/**/*.inc.md"]
    assert excluded("docs/api/README.md", globs)
    assert excluded("docs/getting_started/install.inc.md", globs)
    assert excluded("docs/x.inc.md", globs)
    assert not excluded("docs/getting_started/install.md", globs)


def test_docs_dedup_across_tags(tmp_path):
    a, b = tmp_path / "v0.31.0", tmp_path / "v0.32.0"
    shutil.copytree(ROOT, a)
    shutil.copytree(ROOT, b)
    (b / "docs/features/quantization.md").write_text(
        (b / "docs/features/quantization.md").read_text() + "\nNVFP4 is new in 0.32.\n"
    )
    dates = {"v0.31.0": datetime(2026, 10, 2, tzinfo=UTC), "v0.32.0": datetime(2026, 10, 17, tzinfo=UTC)}
    records, stats = build_docs_records(
        {"v0.31.0": a, "v0.32.0": b}, dates, ["docs/api/**", "docs/**/*.inc.md"], SITE, 20
    )
    by_path = {}
    for r in records:
        by_path.setdefault(r.metadata["path"], []).append(r)
    install = by_path["docs/getting_started/install.md"]
    assert len(install) == 1 and install[0].versions == ["0.31.0", "0.32.0"]
    assert install[0].url == "https://docs.vllm.ai/en/v0.32.0/getting_started/install/"
    assert VERSION_TOKEN not in install[0].body and "/blob/v0.32.0/vllm/sampling.py" in install[0].body
    assert install[0].created_at == "2026-10-02T00:00:00Z" and install[0].updated_at == "2026-10-17T00:00:00Z"
    quant = sorted(by_path["docs/features/quantization.md"], key=lambda r: r.versions)
    assert [r.versions for r in quant] == [["0.31.0"], ["0.32.0"]]
    assert "docs/api/README.md" not in by_path
    assert stats["page_versions_total"] == 6 and stats["unique_records"] == 4


def test_generated_block_substituted_when_available():
    res = render_page(
        read("docs/getting_started/install.md"),
        "getting_started/install.md",
        read,
        SITE,
        generated={"engine-args": "#### `--model`\n\nName of the model."},
    )
    assert res.generated_reconstructed == ["engine-args"] and res.generated_omitted == []
    assert "#### `--model`\n\nName of the model." in res.body
    assert "omitted" not in res.body
