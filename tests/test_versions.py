import pytest

from vllm_rag.ingest.versions import VersionDetector, is_final_release, normalize_tag, version_key

from .conftest import KNOWN_RELEASES, fake_sha_resolver


@pytest.fixture
def det():
    return VersionDetector(KNOWN_RELEASES, fake_sha_resolver)


def first(det, *texts):
    found = det.detect(*texts)
    return (found[0].version, found[0].source, found[0].confidence) if found else None


def test_collect_env_release(det):
    assert first(det, "vLLM Version                 : 0.10.1") == ("0.10.1", "collect_env", "high")


def test_collect_env_dev_build_resolved_via_git_sha(det):
    found = det.detect("vLLM Version : 0.10.1.dev412+gabc1234def (git sha: abc1234def)")
    assert found[0].version == "0.10.1"
    assert found[0].resolution == "git-sha-contained"
    assert found[0].confidence == "high"


def test_nightly_newer_than_all_releases_is_low_confidence(det):
    found = det.detect("vLLM Version : 0.1.dev20051+g487ecf187 (git sha: 487ecf187)")
    assert (found[0].version, found[0].resolution, found[0].confidence) == ("0.32.0", "git-sha-after", "low")


def test_unknown_sha_dev_build_falls_back_to_prerelease_base(det):
    found = det.detect("vLLM Version : 0.11.0rc2.dev45+gdeadbee")
    assert (found[0].version, found[0].resolution) == ("0.11.0", "prerelease-base")


def test_dev_build_with_unknown_base_and_sha_is_dropped(det):
    assert det.detect("vLLM Version : 0.1.dev20051+g9999999") == []


@pytest.mark.parametrize(
    "text,expected",
    [
        ("pip install vllm==0.9.2", ("0.9.2", "pip_pin", "high")),
        ("docker run vllm/vllm-openai:v0.9.2", ("0.9.2", "docker_tag", "high")),
        ("image vllm/vllm-openai-rocm:v0.11.0", ("0.11.0", "docker_tag", "high")),
        ("I'm using vLLM v0.10.0 on H100", ("0.10.0", "text", "medium")),
        ("vllm version: 0.11.0", ("0.11.0", "text", "medium")),
        ("vllm 0.10.1.1 regression", ("0.10.1.1", "text", "medium")),
        ("upgraded vllm to 0.11", None),  # "to" breaks the pattern: no guess
        ("vllm 0.10", ("0.10.0", "text", "low")),  # minor-only
    ],
)
def test_patterns(det, text, expected):
    assert first(det, text) == expected


@pytest.mark.parametrize(
    "text",
    [
        "Python 3.10 with torch 2.8.0",  # no vllm context
        "vllm 3.10",  # not a vLLM release
        "path vllm/v1/engine/core.py line 1.2",
        "transformers==4.55.0",
    ],
)
def test_false_positives_rejected(det, text):
    assert det.detect(text) == []


def test_priority_and_dedup(det):
    found = det.detect(
        "[Bug]: regression in vllm 0.10.0",
        "worked on vllm==0.9.2\nvLLM Version : 0.10.0\nvllm 0.10.0 again",
    )
    # high-confidence detections first (in order of appearance), dedup by version
    assert [(d.version, d.source) for d in found] == [("0.9.2", "pip_pin"), ("0.10.0", "collect_env")]


def test_tag_helpers():
    assert is_final_release("v0.32.0") and is_final_release("v0.10.1.1") and is_final_release("v0.6.1.post1")
    assert not is_final_release("v0.33.0rc3") and not is_final_release("nightly")
    assert normalize_tag("v0.32.0") == "0.32.0"
    assert sorted(["0.10.0", "0.9.2", "0.10.1.1"], key=version_key) == ["0.9.2", "0.10.0", "0.10.1.1"]
