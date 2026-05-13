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
# generate_seasonal_portraits — signature smoke
# ---------------------------------------------------------------------------

def test_generate_seasonal_portraits_signature_accepts_kwargs(tmp_path):
    """Stub: function should be callable with the documented signature.

    Body is implemented in Task 3 (all-cache-hit) + Task 4 (cache-miss);
    this test guards the contract.
    """
    # We expect NotImplementedError until Task 3 lands; raise type guards
    # against accidental renames in subsequent tasks.
    with pytest.raises(NotImplementedError):
        generate_seasonal_portraits(
            photo=REF_PHOTO,
            cache_dir=tmp_path / "cache",
            gemini=None,
            prompt_version=None,
        )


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
