"""matte_template + Format2MatteError contract.

Workstream 3 wraps smm.source_prep.matte.matte_speaker in a sha256-keyed
cache so re-runs against the same template skip the slow RVM ML step.
Tests mock matte_speaker for the cache-hit / cache-miss branches; one
RUN_FFMPEG=1-gated smoke exercises a real RVM pass.
"""
from __future__ import annotations

from smm.format2.matte_cache import Format2MatteError


def test_format2_matte_error_is_runtime_error():
    assert issubclass(Format2MatteError, RuntimeError)


# ---------------------------------------------------------------------------
# template_sha
# ---------------------------------------------------------------------------

import hashlib
from pathlib import Path

import pytest

from smm.format2.matte_cache import template_sha


def test_template_sha_is_64_char_sha256_hex(tmp_path):
    src = tmp_path / "t.mp4"
    src.write_bytes(b"hello world")
    h = template_sha(src)
    assert isinstance(h, str)
    assert len(h) == 64
    assert all(c in "0123456789abcdef" for c in h)


def test_template_sha_matches_hashlib(tmp_path):
    src = tmp_path / "t.mp4"
    payload = b"hello world"
    src.write_bytes(payload)
    assert template_sha(src) == hashlib.sha256(payload).hexdigest()


def test_template_sha_deterministic_for_same_bytes(tmp_path):
    a = tmp_path / "a.mp4"
    b = tmp_path / "b.mp4"
    a.write_bytes(b"X" * 1024)
    b.write_bytes(b"X" * 1024)
    assert template_sha(a) == template_sha(b)


def test_template_sha_differs_across_files(tmp_path):
    a = tmp_path / "a.mp4"
    b = tmp_path / "b.mp4"
    a.write_bytes(b"AAA")
    b.write_bytes(b"BBB")
    assert template_sha(a) != template_sha(b)


def test_template_sha_raises_on_missing_file(tmp_path):
    with pytest.raises(Format2MatteError, match="not found"):
        template_sha(tmp_path / "nope.mp4")


# ---------------------------------------------------------------------------
# matte_template — cache hit + miss (matte_speaker mocked)
# ---------------------------------------------------------------------------

import os

from smm.format2.matte_cache import matte_template
from smm.paths import FORMAT2_MATTE_CACHE_DIR


def test_matte_template_cache_hit_skips_matte_speaker(monkeypatch, tmp_path):
    """If <cache_dir>/<sha[:12]>.mov exists and is non-empty, no RVM call."""
    template = tmp_path / "template.mp4"
    template.write_bytes(b"TEMPLATE-BYTES-FOR-SHA")

    sha = template_sha(template)
    cache_dir = tmp_path / "cache"
    cache_dir.mkdir()
    cached = cache_dir / f"{sha[:12]}.mov"
    cached.write_bytes(b"PROXY-PRORES-MOV-BYTES")

    called = {"count": 0}
    def fake_matte_speaker(*, src, out, force=False, **kwargs):
        called["count"] += 1
        return out
    monkeypatch.setattr(
        "smm.source_prep.matte.matte_speaker", fake_matte_speaker,
    )

    result = matte_template(template, cache_dir=cache_dir)
    assert result == cached.resolve()
    assert called["count"] == 0


def test_matte_template_cache_miss_delegates_to_matte_speaker(monkeypatch, tmp_path):
    """No cached MOV → call matte_speaker → return its output path."""
    template = tmp_path / "template.mp4"
    template.write_bytes(b"BYTES-NEW")
    sha = template_sha(template)
    cache_dir = tmp_path / "cache"

    def fake_matte_speaker(*, src, out, force=False, **kwargs):
        # Caller is responsible for parent.mkdir, which matte_template does.
        Path(out).write_bytes(b"FAKE-MOV")
        return Path(out)

    monkeypatch.setattr(
        "smm.source_prep.matte.matte_speaker", fake_matte_speaker,
    )

    result = matte_template(template, cache_dir=cache_dir)
    expected = cache_dir / f"{sha[:12]}.mov"
    assert result == expected.resolve()
    assert expected.is_file()


def test_matte_template_cache_miss_creates_cache_dir(monkeypatch, tmp_path):
    """First-ever cache use: cache_dir must be created."""
    template = tmp_path / "template.mp4"
    template.write_bytes(b"X")
    cache_dir = tmp_path / "cache-not-yet-existing"
    assert not cache_dir.exists()

    def fake_matte_speaker(*, src, out, force=False, **kwargs):
        Path(out).write_bytes(b"MOV")
        return Path(out)
    monkeypatch.setattr("smm.source_prep.matte.matte_speaker", fake_matte_speaker)

    matte_template(template, cache_dir=cache_dir)
    assert cache_dir.is_dir()


def test_matte_template_cache_hit_with_zero_byte_file_rebuilds(monkeypatch, tmp_path):
    """A 0-byte cached file is treated as corrupt → call matte_speaker."""
    template = tmp_path / "template.mp4"
    template.write_bytes(b"BYTES")
    sha = template_sha(template)
    cache_dir = tmp_path / "cache"
    cache_dir.mkdir()
    corrupt = cache_dir / f"{sha[:12]}.mov"
    corrupt.touch()  # zero bytes
    assert corrupt.stat().st_size == 0

    called = {"count": 0}
    def fake_matte_speaker(*, src, out, force=False, **kwargs):
        called["count"] += 1
        Path(out).write_bytes(b"FRESH")
        return Path(out)
    monkeypatch.setattr("smm.source_prep.matte.matte_speaker", fake_matte_speaker)

    matte_template(template, cache_dir=cache_dir)
    assert called["count"] == 1
    assert corrupt.stat().st_size > 0  # rebuilt


def test_matte_template_default_cache_dir_is_format2_matte_cache_dir(monkeypatch):
    """When cache_dir=None, the default constant is used."""
    seen_caches: list[Path] = []

    def fake_matte_speaker(*, src, out, force=False, **kwargs):
        seen_caches.append(Path(out).parent)
        Path(out).parent.mkdir(parents=True, exist_ok=True)
        Path(out).write_bytes(b"X")
        return Path(out)

    monkeypatch.setattr("smm.source_prep.matte.matte_speaker", fake_matte_speaker)

    # Use a real, unique template under tmp so the sha doesn't collide with
    # any existing cache. We can't easily monkeypatch FORMAT2_MATTE_CACHE_DIR
    # without polluting the real cache; instead, run and clean up after.
    import tempfile
    with tempfile.NamedTemporaryFile(suffix=".mp4", delete=False) as f:
        f.write(b"unique-bytes-for-default-cache-dir-test-" + os.urandom(16))
        tmpl = Path(f.name)
    try:
        result = matte_template(tmpl)  # no cache_dir kwarg
        assert FORMAT2_MATTE_CACHE_DIR in result.parents
        # Clean up the cached MOV we just wrote into the real cache.
        if result.is_file():
            result.unlink()
    finally:
        tmpl.unlink()


def test_matte_template_wraps_matte_speaker_error(monkeypatch, tmp_path):
    """A MatteError from matte_speaker must surface as Format2MatteError."""
    from smm.source_prep.matte import MatteError
    template = tmp_path / "template.mp4"
    template.write_bytes(b"BYTES")
    cache_dir = tmp_path / "cache"

    def fake_matte_speaker(*, src, out, force=False, **kwargs):
        raise MatteError("simulated RVM failure")
    monkeypatch.setattr("smm.source_prep.matte.matte_speaker", fake_matte_speaker)

    with pytest.raises(Format2MatteError, match="simulated RVM failure"):
        matte_template(template, cache_dir=cache_dir)


# ---------------------------------------------------------------------------
# Real RVM smoke (RUN_FFMPEG=1 gated)
# ---------------------------------------------------------------------------

import subprocess
import os as _os
import shutil as _shutil


requires_rvm_smoke = pytest.mark.skipif(
    _os.environ.get("RUN_FFMPEG") != "1"
    or _shutil.which("ffmpeg") is None
    or _shutil.which("ffprobe") is None,
    reason="set RUN_FFMPEG=1 and ensure ffmpeg+ffprobe on PATH",
)


@requires_rvm_smoke
def test_matte_template_real_rvm_smoke(tmp_path):
    """Run a real RVM pass on a tiny synthetic source. Slow (10-30s) — RUN_FFMPEG only.

    Note: RVM on a synthetic color block typically yields a low-confidence
    matte (peak alpha well below the empty-mask threshold). matte_speaker
    LOGS a warning but does NOT raise for low-confidence on the video path,
    so the call should succeed and produce a non-empty MOV. We only assert
    the MOV exists and is non-empty — content correctness is out of scope
    for a smoke test.
    """
    src = tmp_path / "tiny.mp4"
    subprocess.run(
        [
            "ffmpeg", "-y", "-hide_banner", "-loglevel", "error",
            "-f", "lavfi", "-i", "color=c=blue:s=1080x1920:r=25:d=1",
            "-c:v", "libx264", "-pix_fmt", "yuv420p", str(src),
        ],
        check=True, capture_output=True, text=True, timeout=60,
    )
    cache_dir = tmp_path / "cache"
    result = matte_template(src, cache_dir=cache_dir)
    assert result.is_file()
    assert result.stat().st_size > 0


# ---------------------------------------------------------------------------
# Public re-exports
# ---------------------------------------------------------------------------

def test_matte_public_reexports():
    import smm.format2 as f2
    assert f2.matte_template is matte_template
    assert f2.template_sha is template_sha
    assert f2.Format2MatteError is Format2MatteError
