"""Release notes shown as their best-matching bullets (ANS-10)."""

import json

from vllm_rag.rag.release_view import ReleaseBullets, split_bullets

BODY = """## Highlights
- Faster startup
## Bug Fixes
- [Bugfix] GGUF: fix AttributeError 'PosixPath' has no attribute 'startswith' (#21579)
- Fix LoRA crash on TPU (#21000)
* [Model] Add Ovis2.5 (#23084)
"""


def test_split_bullets_keeps_section_and_both_markers():
    assert split_bullets(BODY) == [
        "Highlights: Faster startup",
        "Bug Fixes: [Bugfix] GGUF: fix AttributeError 'PosixPath' has no attribute 'startswith' (#21579)",
        "Bug Fixes: Fix LoRA crash on TPU (#21000)",
        "Bug Fixes: [Model] Add Ovis2.5 (#23084)",
    ]


def test_top_bullets_rank_within_the_release(tmp_path):
    (tmp_path / "release_notes.jsonl").write_text(json.dumps({"id": "release:v1", "body": BODY}) + "\n")
    rb = ReleaseBullets(tmp_path)
    assert "#21579" in rb.top("release:v1", "PosixPath startswith error loading GGUF", 1)[0]
    assert rb.view("release:v1", "PosixPath GGUF", 2).startswith("- Bug Fixes: [Bugfix] GGUF")
    assert rb.view("release:unknown", "x", 3) is None
