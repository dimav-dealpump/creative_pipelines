"""Unit tests for src/smm/recolor/cache.py — pure filesystem + JSON, no SDK/RVM.

Real-world cache lives at assets/smm/recolored_cache/. Tests use tmp_path.
"""
from __future__ import annotations

import json
from pathlib import Path

import dataclasses

import pytest
from PIL import Image

from smm.recolor.cache import CacheEntry, CacheError, RecolorCache


FIXTURE_DIR = Path(__file__).parent / "fixtures" / "smm" / "recolor"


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
    hits = cache.lookup(base="red", contrast="black", prompt_version=1, gemini_model="g")
    assert [e.src_idx for e in hits] == [1, 2]  # sorted by src_idx
    assert [e.output_path for e in hits] == ["out/01.png", "out/02.png"]


def test_lookup_miss_returns_empty(tmp_path):
    cache = RecolorCache(tmp_path)
    _seed_manifest(tmp_path, [])
    assert cache.lookup(base="red", contrast="black", prompt_version=1, gemini_model="g") == []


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
    v1 = cache.lookup(base="red", contrast="black", prompt_version=1, gemini_model="g")
    v2 = cache.lookup(base="red", contrast="black", prompt_version=2, gemini_model="g")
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
    hits = cache.lookup(base="red", contrast="black", prompt_version=1, gemini_model="g")
    assert len(hits) == 1
    assert hits[0].output_path == "out/rb.png"


def test_load_malformed_manifest_raises(tmp_path):
    (tmp_path).mkdir(parents=True, exist_ok=True)
    (tmp_path / "manifest.json").write_text("{ not json ]", encoding="utf-8")
    with pytest.raises(CacheError):
        RecolorCache(tmp_path).load()


def _make_rgba(size=(8, 8), color=(0, 83, 156, 255)) -> Image.Image:
    return Image.new("RGBA", size, color)


def test_write_entry_creates_png_and_manifest(tmp_path):
    cache = RecolorCache(tmp_path)
    img = _make_rgba()
    entry = cache.write_entry(
        rematted_rgba=img,
        base="blue", contrast="white", src_idx=3,
        src_cutout_path="assets/smm/models/cutouts/1000083221.png",
        gemini_model="gemini-2.5-flash-image",
        prompt_version=1,
    )
    # PNG written under <base>__<contrast>/NN.png
    expected_png = tmp_path / "blue__white" / "03.png"
    assert expected_png.is_file()
    # PNG round-trips as RGBA (alpha preserved)
    loaded = Image.open(expected_png)
    assert loaded.mode == "RGBA"
    assert loaded.size == (8, 8)
    # Manifest persisted with one entry
    manifest_rows = json.loads((tmp_path / "manifest.json").read_text())
    assert len(manifest_rows) == 1
    assert manifest_rows[0]["key"] == "blue__white__03"
    assert manifest_rows[0]["base"] == "blue"
    assert manifest_rows[0]["contrast"] == "white"
    assert manifest_rows[0]["src_idx"] == 3
    assert manifest_rows[0]["rematted"] is True
    assert manifest_rows[0]["prompt_version"] == 1
    assert manifest_rows[0]["gemini_model"] == "gemini-2.5-flash-image"
    # created_at is ISO-8601 UTC ending Z
    assert manifest_rows[0]["created_at"].endswith("Z")
    # Returned dataclass matches manifest row
    assert entry.key == "blue__white__03"
    assert entry.output_path == "blue__white/03.png" or entry.output_path.endswith("blue__white/03.png")


def test_write_entry_rejects_non_rgba(tmp_path):
    cache = RecolorCache(tmp_path)
    rgb = Image.new("RGB", (8, 8), (255, 0, 0))
    with pytest.raises(CacheError, match="RGBA"):
        cache.write_entry(
            rematted_rgba=rgb, base="red", contrast="black", src_idx=1,
            src_cutout_path="x", gemini_model="g", prompt_version=1,
        )


def test_write_entry_appends_to_existing_manifest(tmp_path):
    cache = RecolorCache(tmp_path)
    cache.write_entry(
        rematted_rgba=_make_rgba(), base="red", contrast="black", src_idx=1,
        src_cutout_path="x", gemini_model="g", prompt_version=1,
    )
    cache.write_entry(
        rematted_rgba=_make_rgba(), base="red", contrast="black", src_idx=2,
        src_cutout_path="x", gemini_model="g", prompt_version=1,
    )
    rows = json.loads((tmp_path / "manifest.json").read_text())
    assert len(rows) == 2
    assert {r["src_idx"] for r in rows} == {1, 2}


def test_write_entry_invalid_color_key_with_underscore_raises(tmp_path):
    cache = RecolorCache(tmp_path)
    with pytest.raises(CacheError, match="invalid"):
        cache.write_entry(
            rematted_rgba=_make_rgba(), base="bad_name", contrast="black", src_idx=1,
            src_cutout_path="x", gemini_model="g", prompt_version=1,
        )


def test_write_entry_multiword_palette_name_slugifies_path_keeps_human_name(tmp_path):
    """Multi-word palette names (688/1037 xkcd names) must not abort the cache.

    The on-disk dir + key are slugified (space -> hyphen) but the manifest
    base/contrast stay human-readable so lookup() still matches the brief.
    """
    cache = RecolorCache(tmp_path)
    entry = cache.write_entry(
        rematted_rgba=_make_rgba(),
        base="sunshine yellow", contrast="chocolate brown", src_idx=1,
        src_cutout_path="x", gemini_model="g", prompt_version=1,
    )
    # Filesystem path/key are slugged.
    assert (tmp_path / "sunshine-yellow__chocolate-brown" / "01.png").is_file()
    assert entry.key == "sunshine-yellow__chocolate-brown__01"
    assert entry.output_path == "sunshine-yellow__chocolate-brown/01.png"
    # Manifest keeps the human-readable palette names.
    row = json.loads((tmp_path / "manifest.json").read_text())[0]
    assert row["base"] == "sunshine yellow"
    assert row["contrast"] == "chocolate brown"
    # lookup() by the human palette name (as the brief passes it) still hits.
    hits = cache.lookup(
        base="sunshine yellow", contrast="chocolate brown",
        prompt_version=1, gemini_model="g",
    )
    assert len(hits) == 1 and hits[0].src_idx == 1


def test_write_entry_singleword_name_slug_is_identity_backcompat(tmp_path):
    """Single-word names slug to themselves, so the 476 pre-existing
    single-word manifest rows / on-disk dirs are byte-identical."""
    cache = RecolorCache(tmp_path)
    entry = cache.write_entry(
        rematted_rgba=_make_rgba(), base="blue", contrast="white", src_idx=3,
        src_cutout_path="x", gemini_model="g", prompt_version=1,
    )
    assert entry.key == "blue__white__03"
    assert entry.output_path == "blue__white/03.png"
    assert (tmp_path / "blue__white" / "03.png").is_file()


def test_lookup_after_write_round_trip(tmp_path):
    cache = RecolorCache(tmp_path)
    cache.write_entry(
        rematted_rgba=_make_rgba(), base="pink", contrast="navy", src_idx=4,
        src_cutout_path="x", gemini_model="g", prompt_version=1,
    )
    hits = cache.lookup(base="pink", contrast="navy", prompt_version=1, gemini_model="g")
    assert len(hits) == 1 and hits[0].src_idx == 4


def test_write_entry_invalid_color_key_with_tab_raises(tmp_path):
    cache = RecolorCache(tmp_path)
    with pytest.raises(CacheError, match="invalid"):
        cache.write_entry(
            rematted_rgba=_make_rgba(), base="red\t", contrast="black", src_idx=1,
            src_cutout_path="x", gemini_model="g", prompt_version=1,
        )


def test_recolor_module_exports_public_api():
    """The smm.recolor package surface must export the documented names."""
    from smm.recolor import (
        CacheEntry,
        CacheError,
        GeminiImageClient,
        GeminiImageGenAIClient,
        RecolorCache,
        RecolorError,
        recolor_for_segment,
    )
    assert callable(recolor_for_segment)
    # Protocol classes are types
    assert isinstance(GeminiImageClient, type)
    assert issubclass(RecolorError, RuntimeError)
    assert issubclass(CacheError, RuntimeError)
    # The dataclass + transport are usable as classes
    assert isinstance(CacheEntry, type)
    assert isinstance(RecolorCache, type)
    assert isinstance(GeminiImageGenAIClient, type)


def test_lookup_filters_by_gemini_model(tmp_path):
    """Rows produced by a different model are not served — prevents silent
    reuse after a model upgrade without a `_PROMPT_VERSION` bump."""
    cache = RecolorCache(tmp_path)
    _seed_manifest(tmp_path, [
        {"key": "red__black__01", "base": "red", "contrast": "black", "src_idx": 1,
         "src_cutout_path": "x", "output_path": "out/a.png",
         "gemini_model": "gemini-2.5-flash-image",
         "rematted": True, "created_at": "z", "prompt_version": 1},
        {"key": "red__black__02", "base": "red", "contrast": "black", "src_idx": 2,
         "src_cutout_path": "x", "output_path": "out/b.png",
         "gemini_model": "gemini-3.0-image",
         "rematted": True, "created_at": "z", "prompt_version": 1},
    ])
    a = cache.lookup(base="red", contrast="black", prompt_version=1,
                     gemini_model="gemini-2.5-flash-image")
    b = cache.lookup(base="red", contrast="black", prompt_version=1,
                     gemini_model="gemini-3.0-image")
    assert [e.output_path for e in a] == ["out/a.png"]
    assert [e.output_path for e in b] == ["out/b.png"]


def test_lookup_unknown_gemini_model_returns_empty(tmp_path):
    """Seed model A only; lookup for model B returns nothing (no silent fallback)."""
    cache = RecolorCache(tmp_path)
    cache.write_entry(
        rematted_rgba=Image.new("RGBA", (8, 8)), base="red", contrast="black",
        src_idx=1, src_cutout_path="x", gemini_model="model-A", prompt_version=1,
    )
    assert cache.lookup(base="red", contrast="black", prompt_version=1,
                        gemini_model="model-B") == []


def test_write_entry_same_key_different_model_evicts_prior_row(tmp_path):
    """write_entry for the same (base, contrast, src_idx) under a different
    gemini_model evicts the prior manifest row and overwrites the on-disk PNG.

    This is the documented behavior — model is NOT part of the cache key — and
    the consequence is that "rollback to the prior model" requires re-rendering
    through Gemini. lookup(model=A) must return empty after the model-B write,
    and the PNG bytes on disk must be the model-B image.
    """
    cache = RecolorCache(tmp_path)
    cache.write_entry(
        rematted_rgba=_make_rgba(color=(208, 28, 31, 255)),  # model-A: red
        base="red", contrast="black", src_idx=1,
        src_cutout_path="x", gemini_model="model-A", prompt_version=1,
    )
    cache.write_entry(
        rematted_rgba=_make_rgba(color=(0, 83, 156, 255)),  # model-B: blue
        base="red", contrast="black", src_idx=1,
        src_cutout_path="x", gemini_model="model-B", prompt_version=1,
    )

    # Manifest holds exactly one row, owned by model-B.
    rows = json.loads((tmp_path / "manifest.json").read_text())
    assert len(rows) == 1
    assert rows[0]["gemini_model"] == "model-B"

    # lookup(model-A) returns empty even though we wrote it earlier.
    assert cache.lookup(base="red", contrast="black", prompt_version=1,
                        gemini_model="model-A") == []
    hits_b = cache.lookup(base="red", contrast="black", prompt_version=1,
                          gemini_model="model-B")
    assert len(hits_b) == 1

    # PNG bytes on disk are model-B's blue, not model-A's red.
    png_path = tmp_path / "red__black" / "01.png"
    pixel = Image.open(png_path).getpixel((0, 0))
    assert pixel == (0, 83, 156, 255)


def test_write_entry_overwrites_same_key_in_manifest(tmp_path):
    """Re-writing the same (base, contrast, src_idx) leaves exactly one manifest row.

    Without dedup the manifest would grow on every re-render, and lookup() would
    return duplicate entries for the same src_idx.
    """
    cache = RecolorCache(tmp_path)
    first = cache.write_entry(
        rematted_rgba=_make_rgba(color=(208, 28, 31, 255)),
        base="red", contrast="black", src_idx=1,
        src_cutout_path="x", gemini_model="gA", prompt_version=1,
    )
    second = cache.write_entry(
        rematted_rgba=_make_rgba(color=(0, 0, 0, 255)),
        base="red", contrast="black", src_idx=1,
        src_cutout_path="x", gemini_model="gB", prompt_version=1,
    )
    rows = json.loads((tmp_path / "manifest.json").read_text())
    assert len(rows) == 1
    # Last write wins
    assert rows[0]["gemini_model"] == "gB"
    assert first.key == second.key == "red__black__01"
