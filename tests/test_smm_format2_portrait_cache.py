"""Format2PortraitCache: I/O contract for the per-celebrity seasonal portrait cache.

Mirrors smm.recolor.cache.RecolorCache's proven pattern (atomic write,
version-bump invalidation, no caller-built paths) but with a key shape
appropriate for format-2 (photo-sha + season, no base/contrast/src_idx).
"""
from __future__ import annotations

import json
from pathlib import Path

import pytest
from PIL import Image

from smm.format2.portrait_cache import (
    Format2PortraitCache,
    PortraitCacheEntry,
    PortraitCacheError,
)
from smm.paths import FORMAT2_PORTRAITS_CACHE_DIR


def _make_rgba(color=(120, 80, 60, 255)) -> Image.Image:
    return Image.new("RGBA", (16, 16), color)


def test_default_cache_dir_constant_under_assets_smm():
    assert FORMAT2_PORTRAITS_CACHE_DIR.name == "format2_portraits_cache"
    assert FORMAT2_PORTRAITS_CACHE_DIR.parent.name == "smm"


def test_load_empty_cache_returns_empty_list(tmp_path):
    cache = Format2PortraitCache(tmp_path / "cache")
    assert cache.load() == []


def test_write_then_lookup_roundtrip(tmp_path):
    cache = Format2PortraitCache(tmp_path / "cache")
    entry = cache.write_entry(
        rgba=_make_rgba(),
        photo_sha="abc123def456" + "0" * 52,  # full sha256-length string
        season="summer",
        gemini_model="gemini-2.5-flash-image",
        prompt_version=1,
    )
    assert isinstance(entry, PortraitCacheEntry)
    assert entry.season == "summer"
    assert entry.gemini_model == "gemini-2.5-flash-image"
    assert entry.prompt_version == 1

    hits = cache.lookup(
        photo_sha="abc123def456" + "0" * 52,
        season="summer",
        prompt_version=1,
        gemini_model="gemini-2.5-flash-image",
    )
    assert len(hits) == 1
    assert hits[0].photo_sha.startswith("abc123def456")
    # Returned output_path is repo-relative-to-cache; absolute file exists.
    on_disk = cache.cache_dir / hits[0].output_path
    assert on_disk.is_file()


def test_lookup_misses_on_different_photo(tmp_path):
    cache = Format2PortraitCache(tmp_path / "cache")
    cache.write_entry(
        rgba=_make_rgba(), photo_sha="a" * 64, season="summer",
        gemini_model="g", prompt_version=1,
    )
    hits = cache.lookup(photo_sha="b" * 64, season="summer", prompt_version=1, gemini_model="g")
    assert hits == []


def test_lookup_misses_on_different_season(tmp_path):
    cache = Format2PortraitCache(tmp_path / "cache")
    cache.write_entry(
        rgba=_make_rgba(), photo_sha="a" * 64, season="summer",
        gemini_model="g", prompt_version=1,
    )
    hits = cache.lookup(photo_sha="a" * 64, season="winter", prompt_version=1, gemini_model="g")
    assert hits == []


def test_lookup_filters_stale_prompt_version(tmp_path):
    cache = Format2PortraitCache(tmp_path / "cache")
    cache.write_entry(
        rgba=_make_rgba(), photo_sha="a" * 64, season="summer",
        gemini_model="g", prompt_version=1,
    )
    # Same (photo, season, model) but new prompt_version → no hits
    hits = cache.lookup(photo_sha="a" * 64, season="summer", prompt_version=2, gemini_model="g")
    assert hits == []


def test_lookup_filters_stale_gemini_model(tmp_path):
    cache = Format2PortraitCache(tmp_path / "cache")
    cache.write_entry(
        rgba=_make_rgba(), photo_sha="a" * 64, season="summer",
        gemini_model="gemini-2.5-flash-image", prompt_version=1,
    )
    hits = cache.lookup(
        photo_sha="a" * 64, season="summer", prompt_version=1,
        gemini_model="gemini-3.0-experimental",
    )
    assert hits == []


def test_write_rejects_non_rgba_image(tmp_path):
    cache = Format2PortraitCache(tmp_path / "cache")
    with pytest.raises(PortraitCacheError, match="RGBA"):
        cache.write_entry(
            rgba=Image.new("RGB", (16, 16)),
            photo_sha="a" * 64, season="summer",
            gemini_model="g", prompt_version=1,
        )


def test_write_rejects_unknown_season(tmp_path):
    cache = Format2PortraitCache(tmp_path / "cache")
    with pytest.raises(PortraitCacheError, match="season"):
        cache.write_entry(
            rgba=_make_rgba(),
            photo_sha="a" * 64, season="monsoon",
            gemini_model="g", prompt_version=1,
        )


def test_write_rejects_short_photo_sha(tmp_path):
    cache = Format2PortraitCache(tmp_path / "cache")
    with pytest.raises(PortraitCacheError, match="photo_sha"):
        cache.write_entry(
            rgba=_make_rgba(),
            photo_sha="short", season="summer",
            gemini_model="g", prompt_version=1,
        )


def test_on_disk_layout_uses_truncated_sha_subdir(tmp_path):
    cache = Format2PortraitCache(tmp_path / "cache")
    sha = "abcdef0123456789" * 4
    entry = cache.write_entry(
        rgba=_make_rgba(), photo_sha=sha, season="summer",
        gemini_model="g", prompt_version=1,
    )
    assert entry.output_path == f"{sha[:12]}/summer.png"
    assert (cache.cache_dir / sha[:12] / "summer.png").is_file()


def test_rewrite_same_key_overwrites_in_place(tmp_path):
    cache = Format2PortraitCache(tmp_path / "cache")
    cache.write_entry(
        rgba=_make_rgba(color=(1, 1, 1, 255)),
        photo_sha="a" * 64, season="summer",
        gemini_model="g", prompt_version=1,
    )
    cache.write_entry(
        rgba=_make_rgba(color=(2, 2, 2, 255)),
        photo_sha="a" * 64, season="summer",
        gemini_model="g", prompt_version=1,
    )
    # Single manifest row, latest PNG content
    entries = cache.load()
    assert len(entries) == 1
    img = Image.open(cache.cache_dir / entries[0].output_path)
    assert img.getpixel((0, 0)) == (2, 2, 2, 255)


def test_load_raises_on_malformed_json(tmp_path):
    cache_dir = tmp_path / "cache"
    cache_dir.mkdir()
    (cache_dir / "manifest.json").write_text("not json", encoding="utf-8")
    cache = Format2PortraitCache(cache_dir)
    with pytest.raises(PortraitCacheError):
        cache.load()


def test_load_raises_when_manifest_root_not_a_list(tmp_path):
    cache_dir = tmp_path / "cache"
    cache_dir.mkdir()
    (cache_dir / "manifest.json").write_text(json.dumps({"oops": "dict"}), encoding="utf-8")
    cache = Format2PortraitCache(cache_dir)
    with pytest.raises(PortraitCacheError, match="array"):
        cache.load()
