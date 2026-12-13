"""docs/contributing.md is the published copy of CONTRIBUTING.md and must not drift."""

from __future__ import annotations

from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def test_docs_contributing_is_identical_to_the_root_guide() -> None:
    root = (ROOT / "CONTRIBUTING.md").read_text(encoding="utf-8")
    assert (ROOT / "docs" / "contributing.md").read_text(encoding="utf-8") == root
