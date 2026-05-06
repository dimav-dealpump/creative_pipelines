"""Unit tests for src/smm/recolor/pipeline.py.

Gemini and RVM are injected as fakes; cache uses tmp_path. No network, no torch.
"""
from __future__ import annotations

from pathlib import Path

import pytest
from PIL import Image

import smm.recolor.pipeline as recolor_pipeline
from smm.recolor.cache import RecolorCache
from smm.recolor.pipeline import (
    RecolorError,
    _PROMPT_VERSION,
    _list_default_source_cutouts,
    recolor_for_segment,
)


FIXTURE_DIR = Path(__file__).parent / "fixtures" / "smm" / "recolor"


def _make_source_pool(tmp_path: Path, n: int) -> list[Path]:
    """Copy the tiny fixture into n distinct files. Returns sorted paths."""
    src = FIXTURE_DIR / "source_cutout_tiny.png"
    paths = []
    for i in range(1, n + 1):
        p = tmp_path / "cutouts" / f"100008{i:04d}.png"
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes(src.read_bytes())
        paths.append(p)
    return sorted(paths)


class FakeGeminiClient:
    """Returns a canned PIL image (RGB, no alpha) and tracks calls.

    Exposes `model` so pipeline.py's `active_model` lookup matches what
    cache.write_entry persists, and the cache.lookup gemini_model filter
    finds rows we seeded ourselves.
    """

    def __init__(self, *, model: str = "g") -> None:
        self.model = model
        self.calls: list[dict] = []

    def recolor(self, *, source_png: bytes, prompt: str):
        self.calls.append({"prompt": prompt, "src_len": len(source_png)})
        # Simulate Gemini: returns flat RGB (no alpha — that's why we rematte).
        return Image.new("RGB", (8, 8), (0, 83, 156))


def _fake_rematte(rgb: Image.Image) -> Image.Image:
    """Stub RVM: return RGBA with all-opaque alpha so cache.write_entry accepts it."""
    if rgb.mode != "RGB":
        raise AssertionError(f"_fake_rematte expected RGB, got {rgb.mode!r}")
    return rgb.convert("RGBA")


def test_recolor_all_cached_no_gemini_call(tmp_path):
    """Pre-seed cache with 4 entries → recolor_for_segment returns paths, never calls Gemini."""
    cache_dir = tmp_path / "cache"
    cache = RecolorCache(cache_dir)
    sources = _make_source_pool(tmp_path, 10)
    for i in range(1, 5):
        cache.write_entry(
            rematted_rgba=Image.new("RGBA", (8, 8), (208, 28, 31, 255)),
            base="red", contrast="black", src_idx=i,
            src_cutout_path=str(sources[i - 1]),
            gemini_model="g", prompt_version=_PROMPT_VERSION,
        )
    gemini = FakeGeminiClient()

    paths = recolor_for_segment(
        "red", "black", 4,
        source_cutouts=sources,
        cache_dir=cache_dir,
        gemini=gemini,
        rematte_fn=_fake_rematte,
    )
    assert len(paths) == 4
    assert all(p.is_file() for p in paths)
    assert gemini.calls == []  # Gemini never invoked


def test_recolor_partial_cache_calls_gemini_for_missing(tmp_path):
    """Cache has 2 of 4 → Gemini called twice for src_idx 3 and 4."""
    cache_dir = tmp_path / "cache"
    cache = RecolorCache(cache_dir)
    sources = _make_source_pool(tmp_path, 10)
    for i in (1, 2):
        cache.write_entry(
            rematted_rgba=Image.new("RGBA", (8, 8), (208, 28, 31, 255)),
            base="red", contrast="black", src_idx=i,
            src_cutout_path=str(sources[i - 1]),
            gemini_model="g", prompt_version=_PROMPT_VERSION,
        )
    gemini = FakeGeminiClient()

    paths = recolor_for_segment(
        "red", "black", 4,
        source_cutouts=sources,
        cache_dir=cache_dir,
        gemini=gemini,
        rematte_fn=_fake_rematte,
    )
    assert len(paths) == 4
    assert len(gemini.calls) == 2
    # Manifest now has 4 rows total
    rows = cache.lookup(base="red", contrast="black", prompt_version=_PROMPT_VERSION,
                        gemini_model="g")
    assert {r.src_idx for r in rows} == {1, 2, 3, 4}
    # Returned paths are sorted by src_idx so the compositor's row layout is stable
    assert [p.name for p in paths] == ["01.png", "02.png", "03.png", "04.png"]


def test_recolor_writes_manifest_entry_with_correct_metadata(tmp_path):
    """Single fresh recolor → cache row with base, contrast, src_idx, prompt_version.

    Also exercises the `palette` hex-substitution path: when palette hex is
    available, both color tokens in the prompt carry their `#rrggbb` anchor
    so Gemini gets an unambiguous color reference (vs. interpreting the bare
    color name).
    """
    cache_dir = tmp_path / "cache"
    sources = _make_source_pool(tmp_path, 1)
    gemini = FakeGeminiClient()

    paths = recolor_for_segment(
        "blue", "white", 1,
        source_cutouts=sources,
        cache_dir=cache_dir,
        gemini=gemini,
        rematte_fn=_fake_rematte,
        palette={"blue": "#0053a0", "white": "#ffffff"},
    )
    assert len(paths) == 1
    rows = RecolorCache(cache_dir).load()
    assert len(rows) == 1
    row = rows[0]
    assert row.base == "blue"
    assert row.contrast == "white"
    assert row.src_idx == 1
    assert row.prompt_version == _PROMPT_VERSION
    assert row.rematted is True
    assert row.gemini_model  # non-empty string
    # FB5: prompt was substituted with hex codes only (no color names).
    prompt = gemini.calls[0]["prompt"]
    assert "#0053a0" in prompt
    assert "#ffffff" in prompt
    assert "blue" not in prompt.lower()
    assert "white" not in prompt.lower()


def test_recolor_rematte_called_before_cache_write(tmp_path):
    """Rematte must run on every Gemini result; cache only ever sees RGBA."""
    cache_dir = tmp_path / "cache"
    sources = _make_source_pool(tmp_path, 1)
    gemini = FakeGeminiClient()
    rematte_calls: list[Image.Image] = []

    def tracked_rematte(rgb):
        rematte_calls.append(rgb)
        return rgb.convert("RGBA")

    recolor_for_segment(
        "pink", "navy", 1,
        source_cutouts=sources,
        cache_dir=cache_dir,
        gemini=gemini,
        rematte_fn=tracked_rematte,
    )
    assert len(rematte_calls) == 1
    assert rematte_calls[0].mode == "RGB"  # we received Gemini's flat RGB
    # And the on-disk PNG is RGBA
    rows = RecolorCache(cache_dir).load()
    png = cache_dir / rows[0].output_path
    assert Image.open(png).mode == "RGBA"


def test_recolor_insufficient_source_cutouts_raises(tmp_path):
    """Asking for n=5 with only 3 sources and an empty cache → raise."""
    cache_dir = tmp_path / "cache"
    sources = _make_source_pool(tmp_path, 3)
    gemini = FakeGeminiClient()
    with pytest.raises(RecolorError, match="only 3"):
        recolor_for_segment(
            "red", "black", 5,
            source_cutouts=sources,
            cache_dir=cache_dir,
            gemini=gemini,
            rematte_fn=_fake_rematte,
        )


def test_recolor_gemini_failure_raises_recolor_error(tmp_path):
    """Gemini raises → recolor_for_segment wraps as RecolorError; no partial cache state."""
    cache_dir = tmp_path / "cache"
    sources = _make_source_pool(tmp_path, 1)

    class BoomGemini:
        def recolor(self, *, source_png, prompt):
            raise RuntimeError("rate limited")

    with pytest.raises(RecolorError, match="rate limited"):
        recolor_for_segment(
            "red", "black", 1,
            source_cutouts=sources,
            cache_dir=cache_dir,
            gemini=BoomGemini(),
            rematte_fn=_fake_rematte,
        )
    # No cache state created
    assert RecolorCache(cache_dir).load() == []


def test_list_default_source_cutouts_warns_on_skipped_files(tmp_path, monkeypatch, caplog):
    """Non-numeric files in CUTOUTS_DIR are dropped from the pool but logged so
    typos and stale renames don't disappear silently."""
    pool = tmp_path / "cutouts"
    pool.mkdir()
    (pool / "1.png").write_bytes(b"")
    (pool / "2.png").write_bytes(b"")
    (pool / "model_a.png").write_bytes(b"")
    (pool / "_preview.png").write_bytes(b"")

    monkeypatch.setattr(recolor_pipeline, "CUTOUTS_DIR", pool)

    with caplog.at_level("WARNING", logger="smm.recolor"):
        result = _list_default_source_cutouts()

    assert [p.name for p in result] == ["1.png", "2.png"]
    assert any("skipped 2 non-numeric" in r.message for r in caplog.records)
    msg = next(r.message for r in caplog.records if "skipped" in r.message)
    assert "_preview.png" in msg and "model_a.png" in msg


def test_recolor_rematte_failure_raises_recolor_error(tmp_path):
    """Rematte raises (e.g., RVM produced empty mask) → RecolorError; no cache write."""
    cache_dir = tmp_path / "cache"
    sources = _make_source_pool(tmp_path, 1)

    def boom_rematte(rgb):
        raise RuntimeError("RVM empty mask")

    with pytest.raises(RecolorError, match="rematte"):
        recolor_for_segment(
            "red", "black", 1,
            source_cutouts=sources,
            cache_dir=cache_dir,
            gemini=FakeGeminiClient(),
            rematte_fn=boom_rematte,
        )
    assert RecolorCache(cache_dir).load() == []


def test_recolor_prompt_uses_hex_codes_only_no_color_names(tmp_path):
    """FB5: Gemini prompt must reference colors by hex code only.

    Names are ambiguous (Gemini's training distribution may drift); hex codes are
    canonical. Names appear nowhere in the substituted prompt — only the hex.
    """
    cache_dir = tmp_path / "cache"
    sources = _make_source_pool(tmp_path, 1)
    gemini = FakeGeminiClient()

    recolor_for_segment(
        "blue", "white", 1,
        source_cutouts=sources,
        cache_dir=cache_dir,
        gemini=gemini,
        rematte_fn=_fake_rematte,
        palette={"blue": "#0053a0", "white": "#ffffff"},
    )
    prompt = gemini.calls[0]["prompt"]
    # Hex codes present
    assert "#0053a0" in prompt
    assert "#ffffff" in prompt
    # Color names NOT present (case-insensitive)
    assert "blue" not in prompt.lower()
    assert "white" not in prompt.lower()
