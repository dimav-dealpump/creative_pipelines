"""Unit tests for src/smm/recolor/cache.py — pure filesystem + JSON, no SDK/RVM.

Real-world cache lives at assets/smm/recolored_cache/. Tests use tmp_path.
"""
from __future__ import annotations

import json
from pathlib import Path

import dataclasses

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
    with pytest.raises(dataclasses.FrozenInstanceError):
        entry.base = "blue"  # type: ignore[misc]
    assert entry.key == "red__black__01"
    assert entry.prompt_version == 1


def test_cache_load_creates_empty_when_manifest_missing(tmp_path):
    cache = RecolorCache(tmp_path / "cache_dir")
    # No manifest.json yet → load() returns empty list, does not raise.
    assert cache.load() == []


def _seed_manifest(cache_dir: Path, entries: list[dict]) -> None:
    cache_dir.mkdir(parents=True, exist_ok=True)
    (cache_dir / "manifest.json").write_text(json.dumps(entries), encoding="utf-8")


def test_lookup_hit_returns_paths_in_src_idx_order(tmp_path):
    cache = RecolorCache(tmp_path)
    _seed_manifest(tmp_path, [
        {"key": "red__black__02", "base": "red", "contrast": "black", "src_idx": 2,
         "src_cutout_path": "x", "output_path": "out/02.png",
         "gemini_model": "g", "rematted": True, "created_at": "z", "prompt_version": 1},
        {"key": "red__black__01", "base": "red", "contrast": "black", "src_idx": 1,
         "src_cutout_path": "x", "output_path": "out/01.png",
         "gemini_model": "g", "rematted": True, "created_at": "z", "prompt_version": 1},
    ])
    hits = cache.lookup(base="red", contrast="black", prompt_version=1)
    assert [e.src_idx for e in hits] == [1, 2]  # sorted by src_idx
    assert [e.output_path for e in hits] == ["out/01.png", "out/02.png"]


def test_lookup_miss_returns_empty(tmp_path):
    cache = RecolorCache(tmp_path)
    _seed_manifest(tmp_path, [])
    assert cache.lookup(base="red", contrast="black", prompt_version=1) == []


def test_lookup_filters_by_prompt_version(tmp_path):
    cache = RecolorCache(tmp_path)
    _seed_manifest(tmp_path, [
        {"key": "red__black__01", "base": "red", "contrast": "black", "src_idx": 1,
         "src_cutout_path": "x", "output_path": "out/v1.png",
         "gemini_model": "g", "rematted": True, "created_at": "z", "prompt_version": 1},
        {"key": "red__black__01", "base": "red", "contrast": "black", "src_idx": 1,
         "src_cutout_path": "x", "output_path": "out/v2.png",
         "gemini_model": "g", "rematted": True, "created_at": "z", "prompt_version": 2},
    ])
    v1 = cache.lookup(base="red", contrast="black", prompt_version=1)
    v2 = cache.lookup(base="red", contrast="black", prompt_version=2)
    assert len(v1) == 1 and v1[0].output_path == "out/v1.png"
    assert len(v2) == 1 and v2[0].output_path == "out/v2.png"


def test_lookup_does_not_cross_color_pairs(tmp_path):
    cache = RecolorCache(tmp_path)
    _seed_manifest(tmp_path, [
        {"key": "red__black__01", "base": "red", "contrast": "black", "src_idx": 1,
         "src_cutout_path": "x", "output_path": "out/rb.png",
         "gemini_model": "g", "rematted": True, "created_at": "z", "prompt_version": 1},
        {"key": "blue__white__01", "base": "blue", "contrast": "white", "src_idx": 1,
         "src_cutout_path": "x", "output_path": "out/bw.png",
         "gemini_model": "g", "rematted": True, "created_at": "z", "prompt_version": 1},
    ])
    hits = cache.lookup(base="red", contrast="black", prompt_version=1)
    assert len(hits) == 1
    assert hits[0].output_path == "out/rb.png"


def test_load_malformed_manifest_raises(tmp_path):
    (tmp_path).mkdir(parents=True, exist_ok=True)
    (tmp_path / "manifest.json").write_text("{ not json ]", encoding="utf-8")
    with pytest.raises(Exception):  # CacheError
        RecolorCache(tmp_path).load()
