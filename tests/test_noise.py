import pytest

from vllm_rag.ingest.noise import (
    NoiseOptions,
    clean_markdown,
    is_bot,
    noise_reason,
    split_fences,
    summarize_collect_env,
)
from vllm_rag.ingest.roles import RoleClassifier, parse_codeowners


@pytest.mark.parametrize(
    "text",
    [
        "+1",
        "👍",
        "Same issue here!",
        "+1, same issue here!",
        "any update?",
        "Any updates on this?",
        "@maintainer any update?",
        "me too",
        "following",
        "Thanks!",
        "same problem. any progress?",
        "> quoted question\n\n+1",
    ],
)
def test_pings_are_noise(text):
    assert noise_reason(text, "user") == "ping"


@pytest.mark.parametrize(
    "text",
    [
        "Hi, can I be assigned to work on this?",
        "I'd like to take this on. I plan to investigate the non-contiguous CPU tensors.",
        "Hi @robertgshaw2-redhat! Is this issue still open and needing a contributor?",
        "please assign this to me",
        "Is anyone working on this?",
    ],
)
def test_claim_spam_is_noise(text):
    assert noise_reason(text, "user") == "claim"


@pytest.mark.parametrize(
    "text,role",
    [
        ("I'll work on this, fix incoming.", "maintainer"),  # maintainers claiming = signal
        ("There is an open PR for this: #47580, can I work on it?", "user"),  # points at a PR
        ("Same issue with vllm 0.10.1 on H100, setting --enforce-eager fixes it", "user"),
        ("Try setting --data-parallel-size-local 2", "contributor"),
        ("I'd like to work on this:\n```python\nfix()\n```", "user"),  # includes code
    ],
)
def test_substantive_comments_are_kept(text, role):
    assert noise_reason(text, role) is None


def test_empty_and_comment_only_bodies():
    assert noise_reason("", "user") == "empty"
    assert noise_reason("<!-- template -->\n   ", "user") == "empty"


def test_bot_detection():
    assert is_bot({"login": "github-actions", "__typename": "Bot"})
    assert is_bot({"login": "mergify[bot]", "__typename": "User"})
    assert is_bot({"login": "dosubot"})
    assert not is_bot({"login": "alice", "__typename": "User"})
    assert not is_bot(None)


def test_traceback_truncated_keeps_last_frames_and_error_line():
    frames = "".join(f'  File "/vllm/f{i}.py", line {i}, in fn{i}\n    call_{i}()\n' for i in range(20))
    text = f"```\nTraceback (most recent call last):\n{frames}RuntimeError: CUDA error: out of memory\n```"
    out = clean_markdown(text, NoiseOptions(traceback_keep_frames=3))
    assert "Traceback (most recent call last):" in out
    assert "[... 17 frames truncated ...]" in out
    assert 'f19.py", line 19' in out and "call_19()" in out
    assert 'f0.py"' not in out
    assert out.rstrip("`\n").endswith("RuntimeError: CUDA error: out of memory")


def test_traceback_with_vllm_log_prefix_and_carets():
    lines = [
        "(EngineCore_DP0 pid=1) ERROR 08-01 10:00:00 [core.py:700] Traceback (most recent call last):",
        '(EngineCore_DP0 pid=1) ERROR 08-01 10:00:00 [core.py:700]   File "/a.py", line 1, in f',
        "(EngineCore_DP0 pid=1) ERROR 08-01 10:00:00 [core.py:700]     f()",
        "(EngineCore_DP0 pid=1) ERROR 08-01 10:00:00 [core.py:700]     ^^^",
        "(EngineCore_DP0 pid=1) ERROR 08-01 10:00:00 [core.py:700] ValueError: bad",
    ]
    out = clean_markdown("```\n" + "\n".join(lines) + "\n```")
    assert "pid=1" not in out
    assert "^^^" not in out
    assert "ValueError: bad" in out
    assert 'File "/a.py", line 1, in f' in out


def test_unfenced_traceback_is_also_summarized():
    frames = "".join(f'  File "/x{i}.py", line 1, in g\n    g()\n' for i in range(10))
    out = clean_markdown(
        f"It crashed:\n\nTraceback (most recent call last):\n{frames}KeyError: 'x'\n\nThoughts?"
    )
    assert "[... 7 frames truncated ...]" in out
    assert "KeyError: 'x'" in out and "Thoughts?" in out


def test_long_log_block_truncated_keeps_error_lines():
    log = [f"INFO 01-01 00:00:{i % 60:02d} [loader.py:1] loading shard {i}" for i in range(200)]
    log[120] = "ERROR 01-01 00:02:00 [worker.py:9] CUDA error: an illegal memory access was encountered"
    out = clean_markdown("```text\n" + "\n".join(log) + "\n```", NoiseOptions(max_code_block_lines=80))
    assert "loading shard 0" in out and "loading shard 199" in out
    assert "loading shard 100" not in out
    assert "illegal memory access" in out
    assert "lines truncated" in out


def test_short_code_block_untouched():
    block = "```python\nfrom vllm import LLM\nllm = LLM('m')\n```"
    assert clean_markdown(block) == block


def test_collect_env_details_collapsed_to_summary():
    body = (
        "### Your current environment\n\n<details>\n<summary>collect_env</summary>\n\n```text\n"
        "Collecting environment information...\nOS                           : Ubuntu 22.04\n"
        "PyTorch version              : 2.8.0+cu128\nCUDA runtime version         : 12.8.93\n"
        "GPU 0: NVIDIA H200\nGPU 1: NVIDIA H200\nvLLM Version                 : 0.10.1\n"
        + "\n".join(f"[pip3] pkg{i}==1.0" for i in range(100))
        + "\n```\n</details>\n\n### 🐛 Describe the bug\n\nIt breaks."
    )
    out = clean_markdown(body)
    assert "pkg50" not in out
    assert "vLLM 0.10.1" in out and "PyTorch 2.8.0+cu128" in out and "2x NVIDIA H200" in out
    assert "It breaks." in out


def test_summarize_collect_env_handles_missing_fields():
    assert summarize_collect_env("Collecting environment information...\nOS: N/A") == (
        "_Environment (collect_env): details omitted_"
    )


def test_issue_template_checklist_removed():
    body = "Bug text.\n\n### Before submitting a new issue...\n\n- [x] Make sure you already searched"
    assert clean_markdown(body) == "Bug text."


def test_html_comments_images_and_details_tags():
    body = (
        "<!-- hidden -->Look: ![shot](https://x/y.png)\n<details><summary>Logs</summary>\nshort\n</details>"
    )
    out = clean_markdown(body)
    assert "hidden" not in out and "y.png" not in out and "<details>" not in out
    assert "**Logs**" in out and "short" in out


def test_split_fences_handles_unclosed_fence():
    segs = split_fences("a\n```\ncode\nmore")
    assert segs[0] == (False, ["a"])
    assert segs[1][0] is True


def test_codeowners_and_roles():
    owners = parse_codeowners(
        "# comment\n/vllm/attention @alice @Bob @vllm-project/ci-team\n*.md   @carol  # docs\n"
    )
    assert owners == {"alice", "bob", "carol"}
    roles = RoleClassifier(["OWNER", "MEMBER", "COLLABORATOR"], owners)
    assert roles.role({"login": "Alice"}, "CONTRIBUTOR") == "maintainer"
    assert roles.role({"login": "dave"}, "COLLABORATOR") == "maintainer"
    assert roles.role({"login": "erin"}, "CONTRIBUTOR") == "contributor"
    assert roles.role({"login": "frank"}, "NONE") == "user"
    assert roles.role({"login": "github-actions", "__typename": "Bot"}, "NONE") == "bot"


def test_unfenced_collect_env_collapsed_up_to_next_heading():
    body = (
        "### Your current environment\n\nCollecting environment information...\n"
        "PyTorch version: 2.4.0+cpu\nOS: Ubuntu 22.04\n\n"
        + "\n".join(f"[pip3] pkg{i}==1.0" for i in range(50))
        + "\n\n### 🐛 Describe the bug\n\nIt crashes."
    )
    out = clean_markdown(body)
    assert "pkg10" not in out and "PyTorch 2.4.0+cpu" in out
    assert "### 🐛 Describe the bug\n\nIt crashes." in out


def test_traceback_indented_with_nbsp():
    # Recorded shape from issue #10039: indentation copied as non-breaking spaces.
    frames = "".join(f'\xa0\xa0File "/x{i}.py", line 1, in f\n\xa0\xa0\xa0\xa0f()\n' for i in range(10))
    out = clean_markdown(
        f"Traceback (most recent call last):\n{frames}zmq.error.ZMQError: Operation not supported"
    )
    assert "[... 7 frames truncated ...]" in out and "x0.py" not in out
    assert out.endswith("zmq.error.ZMQError: Operation not supported")


def test_headerless_traceback_frames_summarized():
    # Recorded shape from issue #10493: frames pasted without the "Traceback" header.
    frames = "".join(f'  File "/s{i}.py", line {i}, in app\n    await f()\n    ^^^^^^^\n' for i in range(31))
    out = clean_markdown(f"```\n{frames}RuntimeError: boom\n```")
    assert "[... 28 frames truncated ...]" in out and 's30.py", line 30' in out and "s0.py" not in out
    assert "RuntimeError: boom" in out and "^^^" not in out


def test_short_headerless_frame_excerpt_kept_verbatim():
    excerpt = '```\n  File "/a.py", line 1, in f\n    g()\nValueError: x\n```'
    assert clean_markdown(excerpt) == excerpt


def test_bare_package_list_collapsed_keeping_key_packages():
    pkgs = [
        "numpy==1.25.1",
        "nvidia-cublas-cu12==12.4",
        "torch==2.5.1",
        "vllm==0.6.4",
        "pyzmq==26",
        "transformers==4.46",
    ]
    out = clean_markdown("### Env\n\n" + "\n".join(f"[pip3] {p}" for p in pkgs) + "\n\nBug text.")
    assert "[pip3] torch==2.5.1" in out and "[pip3] vllm==0.6.4" in out and "[pip3] transformers==4.46" in out
    assert "numpy" not in out and "[... 3 package lines omitted ...]" in out and "Bug text." in out


def test_unfenced_traceback_with_stripped_indentation():
    # Recorded shape from issue #11763: pasted as prose, so markdown dropped the indentation.
    frames = "".join(f'File "/w{i}.py", line {i}, in run\nreturn step_{i}()\n' for i in range(12))
    out = clean_markdown(f"Traceback (most recent call last):\n{frames}RuntimeError: CUDA error")
    assert "[... 9 frames truncated ...]" in out and "w0.py" not in out and "step_0" not in out
    assert 'w11.py", line 11' in out and "RuntimeError: CUDA error" in out
