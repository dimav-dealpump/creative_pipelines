"""Real-ffmpeg compose_reel smoke (RUN_FFMPEG=1 gated).

Two execution paths, both guarded by RUN_FFMPEG=1:

PRIMARY PATH (real WS3/WS4 artifacts)
--------------------------------------
Active when ALL THREE conditions hold:
  1. RUN_FFMPEG=1
  2. REEL2_TEMPLATE exists on disk  (local asset: assets/smm/reel_format_2_speaker_template.mp4)
  3. GEMINI_API_KEY is set          (portrait generation requires Gemini)

Uses the actual smm.format2 pipeline entrypoints:
  - matte_template(REEL2_TEMPLATE)            — WS3 sha-keyed RVM matte cache
  - generate_seasonal_portraits(photo)         — WS2 Gemini-stylized portraits
  - render_collage / render_reveal             — WS4 PIL overlay renderers
  - splice_name_clip(template, name_clip, …)  — WS3 ffmpeg splice
    (name_clip is synthetic lavfi; no HeyGen network call)
  - compose_reel(…)                           — WS5 filter_complex pass

Asserts: output exists, non-empty, ffprobe-decodable, has video+audio,
duration within 150ms of expected.

FALLBACK PATH (synthetic but real ffmpeg)
------------------------------------------
Active when RUN_FFMPEG=1 but the local template asset is missing OR
GEMINI_API_KEY is unset.

Uses lavfi / Pillow synthetic inputs (same as the original Task-6 commit at
28e4114). This is the REGRESSION GUARD: it catches curly-quote / argv
corruption in the filter_complex string even without the real assets. This
path MUST survive in CI / fresh checkouts.

SKIP
----
Both paths skip when RUN_FFMPEG is not set (default `pytest` / `make test`).
"""
from __future__ import annotations

import os
import shutil
import subprocess
from pathlib import Path

import pytest
from PIL import Image

from smm.format2.brief import CelebrityConfig, Format2Brief
from smm.format2.compositor import compose_reel
from smm.heygen.srt import SrtCue
from smm.paths import REEL2_TEMPLATE, REEL2_TEMPLATE_SRT

# ---------------------------------------------------------------------------
# Environment checks (evaluated once at collection time)
# ---------------------------------------------------------------------------

_ffmpeg_requested = os.environ.get("RUN_FFMPEG") == "1"
_ffmpeg_available = shutil.which("ffmpeg") is not None and shutil.which("ffprobe") is not None
_template_present = REEL2_TEMPLATE.is_file()
_gemini_key_set = bool(os.environ.get("GEMINI_API_KEY"))

# Module-level skip: if RUN_FFMPEG is not set, skip the entire module.
pytestmark = pytest.mark.skipif(
    not _ffmpeg_requested,
    reason="set RUN_FFMPEG=1 to run real-ffmpeg compose smoke",
)

# Whether the real-artifacts path can run.
_real_path_available = _template_present and _gemini_key_set


# ---------------------------------------------------------------------------
# Shared SRT cues (7 cues mirroring the committed template)
# ---------------------------------------------------------------------------

def _make_srt_cues() -> list[SrtCue]:
    """7 SRT cues mirroring the committed template; cues 4-7 are burned."""
    return [
        SrtCue(index=1, start_s=0.000, end_s=3.040,
               text="Do you know what your color season actually is?"),
        SrtCue(index=2, start_s=3.620, end_s=6.360,
               text="Here's what Eva Longoria looks like as a summer."),
        SrtCue(index=3, start_s=7.080, end_s=11.560,
               text="Here's spring, here's autumn, and here's winter."),
        SrtCue(index=4, start_s=12.580, end_s=14.980,
               text="What do you think her real color type is?"),
        SrtCue(index=5, start_s=15.520, end_s=16.920,
               text="Write your guess in the comments."),
        SrtCue(index=6, start_s=17.900, end_s=20.960,
               text="And if you want to build your style based on your own data,"),
        SrtCue(index=7, start_s=21.400, end_s=23.420,
               text="just take the quick quiz in my bio."),
    ]


def _probe_duration(path: Path) -> float:
    out = subprocess.run(
        [
            "ffprobe", "-v", "error",
            "-show_entries", "format=duration",
            "-of", "default=noprint_wrappers=1:nokey=1",
            str(path),
        ],
        capture_output=True, text=True, check=True, timeout=30,
    )
    return float(out.stdout.strip())


def _probe_streams(path: Path) -> list[dict]:
    """Return list of stream dicts from ffprobe -show_streams."""
    out = subprocess.run(
        [
            "ffprobe", "-v", "error",
            "-show_streams", "-of", "json",
            str(path),
        ],
        capture_output=True, text=True, check=True, timeout=30,
    )
    import json
    return json.loads(out.stdout).get("streams", [])


# ---------------------------------------------------------------------------
# Synthetic input builders (shared between fallback + real path for name_clip)
# ---------------------------------------------------------------------------

def _make_synthetic_mp4(tmp_path: Path, name: str, *, duration: float = 24.0) -> Path:
    """Build a synthetic 1080x1920 MP4 + silent audio."""
    out = tmp_path / name
    subprocess.run(
        [
            "ffmpeg", "-y", "-hide_banner", "-loglevel", "error",
            "-f", "lavfi", "-i",
            f"color=c=black:s=1080x1920:d={duration}:r=25",
            "-f", "lavfi", "-i",
            "anullsrc=cl=stereo:r=44100",
            "-t", str(duration),
            "-c:v", "libx264", "-pix_fmt", "yuv420p",
            "-c:a", "aac", "-shortest",
            str(out),
        ],
        check=True, capture_output=True, timeout=120,
    )
    return out


def _make_synthetic_name_clip(tmp_path: Path, *, duration: float = 3.0) -> Path:
    """Synthetic 1080x1920 name_clip (stands in for HeyGen; no network call)."""
    return _make_synthetic_mp4(tmp_path, "name_clip.mp4", duration=duration)


def _make_synthetic_matte(tmp_path: Path, *, duration: float = 24.0) -> Path:
    """Build a synthetic 1080x1920 ProRes 4444 matte MOV (full-opaque white)."""
    out = tmp_path / "matte.mov"
    subprocess.run(
        [
            "ffmpeg", "-y", "-hide_banner", "-loglevel", "error",
            "-f", "lavfi", "-i",
            f"color=c=white:s=1080x1920:d={duration}:r=25",
            "-c:v", "prores_ks", "-profile:v", "4444",
            "-pix_fmt", "yuva444p10le",
            "-t", str(duration),
            str(out),
        ],
        check=True, capture_output=True, timeout=120,
    )
    return out


def _make_synthetic_overlays(tmp_path: Path) -> Path:
    """Build 5 solid-color 1080x1920 RGBA PNGs: collage + 4 reveals."""
    overlays = tmp_path / "overlays"
    overlays.mkdir()
    colors = {
        "collage": (60, 60, 60, 200),
        "reveal_summer": (240, 120, 80, 200),
        "reveal_spring": (240, 200, 80, 200),
        "reveal_autumn": (200, 100, 50, 200),
        "reveal_winter": (40, 60, 120, 200),
    }
    for name, color in colors.items():
        Image.new("RGBA", (1080, 1920), color).save(overlays / f"{name}.png")
    return overlays


def _make_brief() -> Format2Brief:
    return Format2Brief(
        schema_version=1,
        celebrity=CelebrityConfig(
            name="Smoke Test Celebrity",
            photo="/tmp/placeholder_photo.jpg",
        ),
    )


# ---------------------------------------------------------------------------
# Shared assertion helper
# ---------------------------------------------------------------------------

def _assert_valid_reel(out: Path, expected_duration: float) -> None:
    assert out.is_file(), "output file must exist"
    assert out.stat().st_size > 0, "output must not be empty"

    # compose_reel applies a global SPEED-up, so the reel is shorter than
    # its inputs by exactly that factor.
    from smm.format2.compositor import SPEED
    sped_expected = expected_duration / SPEED
    actual_duration = _probe_duration(out)
    assert abs(actual_duration - sped_expected) < 0.15, (
        f"output duration {actual_duration:.3f}s deviates >150ms from "
        f"input/{SPEED} = {sped_expected:.3f}s"
    )

    streams = _probe_streams(out)
    codec_types = {s["codec_type"] for s in streams}
    assert "video" in codec_types, "output must have a video stream"
    assert "audio" in codec_types, "output must have an audio stream"


# ---------------------------------------------------------------------------
# PRIMARY PATH: real WS3/WS4 artifacts
# ---------------------------------------------------------------------------

@pytest.mark.skipif(
    not _real_path_available,
    reason=(
        "primary real-artifacts path requires: "
        "REEL2_TEMPLATE on disk + GEMINI_API_KEY set"
    ),
)
def test_compose_reel_real_artifacts(tmp_path):
    """Full real pipeline: matte_template + generate_seasonal_portraits +
    render_collage + render_reveal + splice_name_clip + compose_reel.

    No HeyGen network call: the name_clip is a synthetic lavfi MP4.

    Real-artifact gaps noted:
      - matte_template may be slow (~minutes) on first run if the sha-keyed
        cache is empty on this machine (format2_matte_cache/).
      - generate_seasonal_portraits makes real Gemini API calls on cache miss
        (FORMAT2_PORTRAITS_CACHE_DIR); subsequent runs are instant.
    """
    if not _ffmpeg_available:
        pytest.skip("ffmpeg/ffprobe not on PATH")

    from smm.format2.matte_cache import matte_template
    from smm.format2.portrait_gen import generate_seasonal_portraits
    from smm.format2.overlays import render_collage, render_reveal
    from smm.format2.splice import splice_name_clip, SpliceBudget
    from smm.heygen.srt import parse_srt

    # Step 1: real matte from WS3 (uses sha-keyed cache).
    matte = matte_template(REEL2_TEMPLATE)
    assert matte.is_file(), f"matte_template returned non-existent path: {matte}"

    # Step 2: real seasonal portraits from WS2 (uses Gemini + portrait cache).
    # Use the committed sample_photo.jpg as the reference photo.
    sample_photo = Path("tests/fixtures/smm/format2/sample_photo.jpg")
    portraits = generate_seasonal_portraits(sample_photo)
    assert set(portraits.keys()) == {"summer", "spring", "autumn", "winter"}
    for season, p in portraits.items():
        assert Path(p).is_file(), f"portrait for {season} missing: {p}"

    # Step 3: real WS4 overlays (PIL renderers, no network).
    overlays_dir = tmp_path / "overlays"
    overlays_dir.mkdir()
    collage_png = overlays_dir / "collage.png"
    render_collage(
        portraits=portraits,
        name="Smoke Test Celebrity",
        output_path=collage_png,
    )
    assert collage_png.is_file()
    for season in ("summer", "spring", "autumn", "winter"):
        reveal_png = overlays_dir / f"reveal_{season}.png"
        render_reveal(
            portrait_path=portraits[season],
            season=season,
            output_path=reveal_png,
        )
        assert reveal_png.is_file()

    # Step 4: real WS3 splice (no HeyGen; synthetic name_clip).
    name_clip = _make_synthetic_name_clip(tmp_path, duration=2.5)
    spliced = tmp_path / "spliced.mp4"
    splice_name_clip(REEL2_TEMPLATE, name_clip, spliced, budget=SpliceBudget.default())
    assert spliced.is_file()

    # Step 5: real SRT cues from the committed template SRT.
    srt_cues = parse_srt(REEL2_TEMPLATE_SRT)

    # Step 6: real compose_reel (WS5 filter_complex pass).
    brief = _make_brief()
    out = tmp_path / "reel.mp4"
    result = compose_reel(
        spliced=spliced,
        matte=matte,
        overlays_dir=overlays_dir,
        brief=brief,
        srt_cues=srt_cues,
        out_path=out,
    )

    assert result == out.resolve(), "compose_reel must return resolved out_path"
    expected_duration = _probe_duration(spliced)
    _assert_valid_reel(out, expected_duration)


# ---------------------------------------------------------------------------
# FALLBACK PATH: synthetic inputs, real ffmpeg execution
#
# This is the REGRESSION GUARD: catches curly-quote / argv corruption in the
# filter_complex string even without the local template asset or Gemini key.
# It MUST survive in CI and fresh developer checkouts.
# ---------------------------------------------------------------------------

def test_compose_reel_synthetic_inputs_real_ffmpeg(tmp_path):
    """Real filter_complex pass with synthetic (lavfi/Pillow) inputs.

    Active when RUN_FFMPEG=1 (regardless of template/Gemini presence).
    This is a deliberate fallback: it ensures the filter_complex string
    syntax is valid even when the real WS3/WS4 artifacts are not available.

    What this test DOES verify (which mock-based tests cannot):
        - filter_complex string parses and executes without ffmpeg errors
        - All 7 -i inputs accepted by ffmpeg
        - Codec args (libx264/yuv420p/aac) are accepted by the installed ffmpeg
        - Output is a valid MP4 with video+audio streams
        - Duration is within 150ms of the input duration
    """
    if not _ffmpeg_available:
        pytest.skip("ffmpeg/ffprobe not on PATH")

    duration = 24.0
    spliced = _make_synthetic_mp4(tmp_path, "spliced.mp4", duration=duration)
    matte = _make_synthetic_matte(tmp_path, duration=duration)
    overlays = _make_synthetic_overlays(tmp_path)
    brief = _make_brief()
    srt_cues = _make_srt_cues()
    out = tmp_path / "reel.mp4"

    result = compose_reel(
        spliced=spliced,
        matte=matte,
        overlays_dir=overlays,
        brief=brief,
        srt_cues=srt_cues,
        out_path=out,
    )

    assert result == out.resolve(), "compose_reel must return resolved out_path"
    _assert_valid_reel(out, duration)
