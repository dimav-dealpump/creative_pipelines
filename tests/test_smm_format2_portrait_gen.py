"""generate_seasonal_portraits + photo_hash contract.

The public surface lives in smm.format2.portrait_gen. Workstream 2 implements
the cache-keyed Gemini stylize loop; workstream 5 (orchestrator) wires it
into the per-reel pipeline.
"""
from __future__ import annotations

import hashlib
from pathlib import Path

import pytest
from PIL import Image

from smm.format2.portrait_gen import (
    Format2PortraitError,
    generate_seasonal_portraits,
    photo_hash,
)
from smm.format2.seasons import SEASON_ORDER

FIXTURE_DIR = Path("tests/fixtures/smm/format2")
REF_PHOTO = FIXTURE_DIR / "reference_photo.png"
SAMPLE_PHOTO = FIXTURE_DIR / "sample_photo.jpg"  # committed by WS1


# ---------------------------------------------------------------------------
# photo_hash
# ---------------------------------------------------------------------------

def test_photo_hash_is_64_char_sha256_hex():
    h = photo_hash(REF_PHOTO)
    assert isinstance(h, str)
    assert len(h) == 64
    assert all(c in "0123456789abcdef" for c in h)


def test_photo_hash_deterministic_for_same_bytes(tmp_path):
    a = tmp_path / "a.png"
    b = tmp_path / "b.png"
    payload = REF_PHOTO.read_bytes()
    a.write_bytes(payload)
    b.write_bytes(payload)
    assert photo_hash(a) == photo_hash(b)


def test_photo_hash_differs_across_files():
    assert photo_hash(REF_PHOTO) != photo_hash(SAMPLE_PHOTO)


def test_photo_hash_matches_hashlib_sha256_of_file_bytes():
    expected = hashlib.sha256(REF_PHOTO.read_bytes()).hexdigest()
    assert photo_hash(REF_PHOTO) == expected


def test_photo_hash_raises_on_missing_file(tmp_path):
    with pytest.raises(Format2PortraitError, match="not found"):
        photo_hash(tmp_path / "nope.png")


# ---------------------------------------------------------------------------
# Task 3 — all-cache-hit path
# ---------------------------------------------------------------------------

class _RecordingGeminiClient:
    """GeminiImageClient stub. Tracks every call and returns a canned RGB.

    Lives at module scope (not inside a single test) so multiple tests can
    share the stub setup without copy-paste.
    """

    def __init__(self, *, model: str = "fake-gemini-1") -> None:
        self.model = model
        self.calls: list[dict] = []

    def recolor(self, *, source_png: bytes, prompt: str):
        self.calls.append({"prompt": prompt, "src_len": len(source_png)})
        return Image.new("RGB", (16, 16), (50, 80, 110))


def _seed_full_cache(cache_dir: Path, photo: Path, *, model: str, version: int) -> None:
    """Pre-populate the cache with all 4 seasons for `photo`."""
    from smm.format2.portrait_cache import Format2PortraitCache
    cache = Format2PortraitCache(cache_dir)
    sha = photo_hash(photo)
    for season in SEASON_ORDER:
        cache.write_entry(
            rgba=Image.new("RGBA", (16, 16), (10, 10, 10, 255)),
            photo_sha=sha,
            season=season,
            gemini_model=model,
            prompt_version=version,
        )


def test_all_cache_hit_skips_gemini(tmp_path):
    cache_dir = tmp_path / "cache"
    _seed_full_cache(cache_dir, REF_PHOTO, model="fake-gemini-1", version=1)
    gemini = _RecordingGeminiClient(model="fake-gemini-1")

    paths = generate_seasonal_portraits(
        photo=REF_PHOTO,
        cache_dir=cache_dir,
        gemini=gemini,
        prompt_version=1,
    )
    assert gemini.calls == []
    assert set(paths.keys()) == set(SEASON_ORDER)
    for p in paths.values():
        assert p.is_file()


def test_all_cache_hit_returns_dict_keyed_by_season_in_order(tmp_path):
    cache_dir = tmp_path / "cache"
    _seed_full_cache(cache_dir, REF_PHOTO, model="fake-gemini-1", version=1)
    gemini = _RecordingGeminiClient(model="fake-gemini-1")

    paths = generate_seasonal_portraits(
        photo=REF_PHOTO,
        cache_dir=cache_dir,
        gemini=gemini,
        prompt_version=1,
    )
    # Python dicts are insertion-ordered (3.7+). Verify season order.
    assert tuple(paths.keys()) == SEASON_ORDER


# ---------------------------------------------------------------------------
# Task 4 — cache-miss path
# ---------------------------------------------------------------------------

def test_cache_miss_invokes_gemini_per_missing_season(tmp_path):
    cache_dir = tmp_path / "cache"
    gemini = _RecordingGeminiClient(model="fake-gemini-1")

    paths = generate_seasonal_portraits(
        photo=REF_PHOTO,
        cache_dir=cache_dir,
        gemini=gemini,
        prompt_version=1,
    )
    assert len(gemini.calls) == 4
    assert set(paths.keys()) == set(SEASON_ORDER)
    # Each output PNG written to disk and is RGBA
    for p in paths.values():
        assert p.is_file()
        from PIL import Image as _Img
        with _Img.open(p) as im:
            assert im.mode == "RGBA"


def test_cache_miss_writes_to_cache_with_correct_key(tmp_path):
    from smm.format2.portrait_cache import Format2PortraitCache
    cache_dir = tmp_path / "cache"
    gemini = _RecordingGeminiClient(model="fake-gemini-1")

    generate_seasonal_portraits(
        photo=REF_PHOTO,
        cache_dir=cache_dir,
        gemini=gemini,
        prompt_version=7,
    )
    cache = Format2PortraitCache(cache_dir)
    rows = cache.load()
    assert len(rows) == 4
    seasons = {r.season for r in rows}
    assert seasons == set(SEASON_ORDER)
    for r in rows:
        assert r.gemini_model == "fake-gemini-1"
        assert r.prompt_version == 7
        assert r.photo_sha == photo_hash(REF_PHOTO)


def test_cache_miss_passes_correct_prompt_per_season(tmp_path):
    from smm.format2.seasons import get_seasons
    cache_dir = tmp_path / "cache"
    gemini = _RecordingGeminiClient(model="fake-gemini-1")

    generate_seasonal_portraits(
        photo=REF_PHOTO,
        cache_dir=cache_dir,
        gemini=gemini,
        prompt_version=1,
    )
    _, seasons_map = get_seasons()
    sent_prompts = [c["prompt"] for c in gemini.calls]
    # Calls happen in SEASON_ORDER; prompts must match.
    expected = [seasons_map[s].prompt for s in SEASON_ORDER]
    assert sent_prompts == expected


def test_cache_miss_sends_png_bytes_to_gemini(tmp_path):
    cache_dir = tmp_path / "cache"
    gemini = _RecordingGeminiClient(model="fake-gemini-1")

    generate_seasonal_portraits(
        photo=REF_PHOTO,
        cache_dir=cache_dir,
        gemini=gemini,
        prompt_version=1,
    )
    # Each call should have non-empty source_png bytes
    for call in gemini.calls:
        assert call["src_len"] > 0


def test_partial_cache_miss_only_calls_gemini_for_missing(tmp_path):
    """Pre-seed 2 of 4 seasons; expect Gemini called twice for the rest."""
    cache_dir = tmp_path / "cache"
    from smm.format2.portrait_cache import Format2PortraitCache
    sha = photo_hash(REF_PHOTO)
    cache = Format2PortraitCache(cache_dir)
    for s in ("summer", "spring"):
        cache.write_entry(
            rgba=Image.new("RGBA", (16, 16), (1, 2, 3, 255)),
            photo_sha=sha, season=s,
            gemini_model="fake-gemini-1", prompt_version=1,
        )
    gemini = _RecordingGeminiClient(model="fake-gemini-1")

    paths = generate_seasonal_portraits(
        photo=REF_PHOTO,
        cache_dir=cache_dir,
        gemini=gemini,
        prompt_version=1,
    )
    # Two cache hits, two Gemini calls
    assert len(gemini.calls) == 2
    # Calls should be for autumn + winter, in SEASON_ORDER
    from smm.format2.seasons import get_seasons
    _, seasons_map = get_seasons()
    expected_prompts = [seasons_map["autumn"].prompt, seasons_map["winter"].prompt]
    assert [c["prompt"] for c in gemini.calls] == expected_prompts
    assert tuple(paths.keys()) == SEASON_ORDER


# ---------------------------------------------------------------------------
# Task 5 — failure semantics + version invalidation + re-exports
# ---------------------------------------------------------------------------

class _FailingGeminiClient:
    """Stub that raises on the Nth call (1-indexed). Tracks all calls."""

    def __init__(self, *, model: str, fail_on_call: int) -> None:
        self.model = model
        self.fail_on_call = fail_on_call
        self.calls: list[dict] = []

    def recolor(self, *, source_png: bytes, prompt: str):
        self.calls.append({"prompt": prompt})
        if len(self.calls) == self.fail_on_call:
            raise RuntimeError("simulated Gemini transport error")
        return Image.new("RGB", (16, 16), (33, 66, 99))


def test_gemini_failure_raises_with_season_in_message(tmp_path):
    gemini = _FailingGeminiClient(model="fake-gemini-1", fail_on_call=1)
    with pytest.raises(Format2PortraitError, match="summer"):
        generate_seasonal_portraits(
            photo=REF_PHOTO,
            cache_dir=tmp_path / "cache",
            gemini=gemini,
            prompt_version=1,
        )


def test_gemini_failure_after_partial_success_persists_earlier_cache(tmp_path):
    """Season 3 fails; seasons 1 & 2 should already be on disk for resume.

    Failure on autumn (3rd call) → expect summer + spring rows in cache,
    no autumn or winter rows.
    """
    from smm.format2.portrait_cache import Format2PortraitCache
    cache_dir = tmp_path / "cache"
    gemini = _FailingGeminiClient(model="fake-gemini-1", fail_on_call=3)
    with pytest.raises(Format2PortraitError, match="autumn"):
        generate_seasonal_portraits(
            photo=REF_PHOTO,
            cache_dir=cache_dir,
            gemini=gemini,
            prompt_version=1,
        )
    cache = Format2PortraitCache(cache_dir)
    rows = cache.load()
    seasons_written = {r.season for r in rows}
    assert seasons_written == {"summer", "spring"}


def test_version_bump_invalidates_cache_and_recalls_gemini(tmp_path):
    cache_dir = tmp_path / "cache"
    _seed_full_cache(cache_dir, REF_PHOTO, model="fake-gemini-1", version=1)
    gemini = _RecordingGeminiClient(model="fake-gemini-1")

    # Call with prompt_version=2 → all rows are v1 → all miss → 4 Gemini calls
    paths = generate_seasonal_portraits(
        photo=REF_PHOTO,
        cache_dir=cache_dir,
        gemini=gemini,
        prompt_version=2,
    )
    assert len(gemini.calls) == 4
    assert set(paths.keys()) == set(SEASON_ORDER)


def test_model_bump_invalidates_cache_and_recalls_gemini(tmp_path):
    cache_dir = tmp_path / "cache"
    _seed_full_cache(cache_dir, REF_PHOTO, model="fake-gemini-1", version=1)
    gemini = _RecordingGeminiClient(model="fake-gemini-2")  # different model

    paths = generate_seasonal_portraits(
        photo=REF_PHOTO,
        cache_dir=cache_dir,
        gemini=gemini,
        prompt_version=1,
    )
    assert len(gemini.calls) == 4
    assert set(paths.keys()) == set(SEASON_ORDER)


def test_prompt_version_defaults_from_seasons_json(tmp_path):
    """When prompt_version=None, the value comes from seasons.json's `version`."""
    from smm.format2.seasons import prompt_version as _pv
    cache_dir = tmp_path / "cache"
    gemini = _RecordingGeminiClient(model="fake-gemini-1")
    generate_seasonal_portraits(
        photo=REF_PHOTO,
        cache_dir=cache_dir,
        gemini=gemini,
        prompt_version=None,
    )
    from smm.format2.portrait_cache import Format2PortraitCache
    cache = Format2PortraitCache(cache_dir)
    rows = cache.load()
    for r in rows:
        assert r.prompt_version == _pv()


# ---------------------------------------------------------------------------
# Public re-exports from smm.format2
# ---------------------------------------------------------------------------

def test_public_reexports_from_smm_format2():
    import smm.format2 as f2
    assert f2.generate_seasonal_portraits is generate_seasonal_portraits
    assert f2.photo_hash is photo_hash
    assert f2.Format2PortraitError is Format2PortraitError


def test_failure_then_resume_only_calls_gemini_for_remaining_seasons(tmp_path):
    """End-to-end resume: 1st call fails on autumn, 2nd call recovers.

    Validates the no-silent-fallback + partial-success-persists contract
    end-to-end: cache state after a failure must let a retry skip the
    already-stylized seasons and only re-invoke Gemini for the remainder.
    """
    cache_dir = tmp_path / "cache"
    failing = _FailingGeminiClient(model="fake-gemini-1", fail_on_call=3)
    with pytest.raises(Format2PortraitError, match="autumn"):
        generate_seasonal_portraits(
            photo=REF_PHOTO,
            cache_dir=cache_dir,
            gemini=failing,
            prompt_version=1,
        )
    # First-call invariants: 3 Gemini calls (summer/spring succeed, autumn raises).
    assert len(failing.calls) == 3

    # Second call uses a working client; cache should hit summer + spring,
    # only call Gemini for autumn + winter.
    recovering = _RecordingGeminiClient(model="fake-gemini-1")
    paths = generate_seasonal_portraits(
        photo=REF_PHOTO,
        cache_dir=cache_dir,
        gemini=recovering,
        prompt_version=1,
    )
    assert len(recovering.calls) == 2
    assert tuple(paths.keys()) == SEASON_ORDER
    for p in paths.values():
        assert p.is_file()
