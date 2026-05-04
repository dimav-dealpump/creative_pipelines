"""Unit tests for src/smm/recolor/cache.py — pure filesystem + JSON, no SDK/RVM.

Real-world cache lives at assets/smm/recolored_cache/. Tests use tmp_path.
"""
from __future__ import annotations

from pathlib import Path

import pytest

from smm.recolor.cache import CacheEntry, RecolorCache


FIXTURE_DIR = Path(__file__).parent / "fixtures" / "smm" / "recolor"
SRC_TINY = FIXTURE_DIR / "source_cutout_tiny.png"


def test_cache_entry_is_frozen_dataclass():
    entry = CacheEntry(
        key="red__black__01",
        base="red", contrast="black", src_idx=1,
        src_cutout_path="assets/smm/models/cutouts/1000083219.png",
        output_path="assets/smm/recolored_cache/red__black/01.png",
        gemini_model="gemini-2.5-flash-image",
        rematted=True,
        created_at="2026-04-30T12:34:56Z",
        prompt_version=1,
    )
    with pytest.raises(Exception):
        # frozen dataclass → assignment must fail
        entry.base = "blue"  # type: ignore[misc]
    assert entry.key == "red__black__01"
    assert entry.prompt_version == 1


def test_cache_load_creates_empty_when_manifest_missing(tmp_path):
    cache = RecolorCache(tmp_path / "cache_dir")
    # No manifest.json yet → load() returns empty list, does not raise.
    assert cache.load() == []
