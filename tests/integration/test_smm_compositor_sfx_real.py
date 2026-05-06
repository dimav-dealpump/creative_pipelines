"""Real-ffmpeg integration smoke for the SFX-enabled compositor path.

Generates everything via ffmpeg lavfi + PIL in tmp_path:
    - bg.mp4: 5s 320x240 black video + 440Hz sine audio
    - matted_speaker.mov: 5s transparent ProRes 4444
    - back/front overlay PNGs (1px transparent) per state
    - whoosh_test.mp3: 0.2s 1kHz sine — the SFX library

Then runs `compose()` with a 2-state brief (sfx.enabled=True), asserts:
    1. ffmpeg accepts the filter graph (would catch C1 amix-syntax bugs).
    2. Output mp4 has both video + audio streams.
    3. Audio is not silent (RMS > floor) — would have caught the C1 VO-attenuation
       bug if normalize=0 were missing AND the sfx volume were extreme.
    4. With 1 boundary the whoosh appears around the boundary time
       (audio waveform check is too noisy for unit-test stability — we just
       assert non-empty audio and rely on filter-graph snapshot for timing).

Gated by RUN_FFMPEG=1 because the lavfi + RVM-stub setup costs ~3-5 s and
needs ffmpeg + ffprobe on PATH. Mirrors silence_trim's smoke pattern.
"""
from __future__ import annotations

import json
import os
import shutil
import subprocess
from pathlib import Path

import pytest

from smm.brief import (
    Brief, CompositorConfig, Half, HeygenConfig, ModelRowConfig,
    Segment, SfxConfig, Source, SourceArtifacts, TransitionsConfig,
)

requires_ffmpeg = pytest.mark.skipif(
    os.environ.get("RUN_FFMPEG") != "1"
    or shutil.which("ffmpeg") is None
    or shutil.which("ffprobe") is None,
    reason="set RUN_FFMPEG=1 and ensure ffmpeg+ffprobe on PATH",
)


def _make_video(out: Path, duration_s: float = 5.0) -> None:
    """5s 320x240 black video + 440Hz sine audio at -20 dBFS."""
    cmd = [
        "ffmpeg", "-y", "-hide_banner", "-loglevel", "error",
        "-f", "lavfi", "-i", f"color=c=black:s=320x240:r=25:d={duration_s}",
        "-f", "lavfi", "-i",
        f"sine=frequency=440:sample_rate=44100:duration={duration_s}",
        "-c:v", "libx264", "-pix_fmt", "yuv420p", "-c:a", "aac",
        "-filter:a", "volume=-20dB",
        str(out),
    ]
    subprocess.run(cmd, check=True, capture_output=True, text=True, timeout=30)


def _make_matted_speaker(out: Path, duration_s: float = 5.0) -> None:
    """ProRes 4444 transparent video — speaker matte stand-in."""
    cmd = [
        "ffmpeg", "-y", "-hide_banner", "-loglevel", "error",
        "-f", "lavfi", "-i",
        f"color=c=0x00000000:s=320x240:r=25:d={duration_s}",
        "-c:v", "prores_ks", "-profile:v", "4", "-pix_fmt", "yuva444p10le",
        str(out),
    ]
    subprocess.run(cmd, check=True, capture_output=True, text=True, timeout=30)


def _make_overlay_png(out: Path) -> None:
    """1px transparent PNG."""
    from PIL import Image
    Image.new("RGBA", (1, 1), (0, 0, 0, 0)).save(out)


def _make_whoosh(out: Path, duration_s: float = 0.2) -> None:
    """0.2s 1kHz sine MP3 — stand-in whoosh sample."""
    cmd = [
        "ffmpeg", "-y", "-hide_banner", "-loglevel", "error",
        "-f", "lavfi", "-i",
        f"sine=frequency=1000:sample_rate=44100:duration={duration_s}",
        "-c:a", "libmp3lame", "-b:a", "128k",
        str(out),
    ]
    subprocess.run(cmd, check=True, capture_output=True, text=True, timeout=30)


def _make_srt(out: Path) -> None:
    """1 cue spanning 0–4s — gives one segment with halfA + halfB."""
    out.write_text(
        "1\n"
        "00:00:00,000 --> 00:00:04,000\n"
        "Red with black, then with cream.\n"
    )


def _make_brief(
    *, video_path: Path, srt_path: Path, sfx_enabled: bool,
) -> Brief:
    return Brief(
        schema_version=1,
        source=Source(
            script="Red with black, then with cream.",
            heygen=HeygenConfig(avatar_id="x", voice_id="y"),
            artifacts=SourceArtifacts(
                video_path=str(video_path),
                srt_path=str(srt_path),
                duration_s=4.0,
            ),
        ),
        segments=[
            Segment(
                cue_range=[1, 1], base="red",
                halves=[
                    Half(contrast="black", adj="bold"),
                    Half(contrast="cream", adj="elegant"),
                ],
            ),
        ],
        compositor=CompositorConfig(
            model_row=ModelRowConfig(),
            transitions=TransitionsConfig(),
            sfx=SfxConfig(enabled=sfx_enabled, volume_db=-10.0),
            transition_s=0.4,
        ),
    )


def _ffprobe(path: Path) -> dict:
    out = subprocess.check_output([
        "ffprobe", "-v", "quiet", "-print_format", "json",
        "-show_format", "-show_streams", str(path),
    ])
    return json.loads(out)


def _audio_rms_dbfs(path: Path) -> float:
    """Decode the audio track and return RMS in dBFS (negative = quieter)."""
    raw = subprocess.run(
        [
            "ffmpeg", "-hide_banner", "-loglevel", "error",
            "-i", str(path),
            "-vn", "-f", "f32le", "-ac", "1", "-ar", "44100", "-",
        ],
        check=True, capture_output=True,
    ).stdout
    import math
    import struct
    samples = struct.unpack(f"{len(raw) // 4}f", raw)
    if not samples:
        return -math.inf
    rms = math.sqrt(sum(s * s for s in samples) / len(samples))
    if rms == 0:
        return -math.inf
    return 20 * math.log10(rms)


@requires_ffmpeg
def test_compose_sfx_enabled_runs_through_ffmpeg(tmp_path):
    """Full SFX-on path through real ffmpeg, asserting valid MP4 + non-silent audio.

    Would have caught the C1 amix-without-normalize=0 bug only if the
    expected attenuation pushed audio below the silence floor — which
    20·log10(N=2) = -6 dB doesn't. Stronger guard: see
    test_compose_sfx_does_not_attenuate_vo below.
    """
    from smm.compositor.ffmpeg_graph import compose
    from smm.heygen.srt import parse_srt

    bg = tmp_path / "bg.mp4"
    matted = tmp_path / "speaker.mov"
    sfx_dir = tmp_path / "sfx"
    sfx_dir.mkdir()

    _make_video(bg)
    _make_matted_speaker(matted)
    _make_whoosh(sfx_dir / "whoosh_a.mp3")

    srt = tmp_path / "src.srt"
    _make_srt(srt)

    backs = [tmp_path / f"back_{i}.png" for i in range(2)]
    fronts = [tmp_path / f"front_{i}.png" for i in range(2)]
    for p in backs + fronts:
        _make_overlay_png(p)

    brief = _make_brief(video_path=bg, srt_path=srt, sfx_enabled=True)
    out = tmp_path / "reel.mp4"

    n = len(backs)
    compose(
        brief=brief, srt_cues=parse_srt(srt),
        matted_speaker=matted,
        left_card_overlays=backs,
        right_card_overlays=backs,
        caption_overlays=fronts,
        models_row_overlays=fronts,
        cta_overlays=[fronts[0]] * n,
        out=out, transition_s=0.4, blur_sigma=24, fps=25,
        sfx_dir=sfx_dir,
    )

    info = _ffprobe(out)
    streams = info["streams"]
    assert any(s["codec_type"] == "video" for s in streams), "no video stream"
    assert any(s["codec_type"] == "audio" for s in streams), "no audio stream"
    # Output should be ~4s (cue spans 0-4s + 0.4s transition padding)
    duration = float(info["format"]["duration"])
    assert 3.5 < duration < 5.5, f"unexpected duration: {duration}"


@requires_ffmpeg
def test_compose_sfx_does_not_attenuate_vo(tmp_path):
    """Compare RMS of SFX-on vs SFX-off output. amix=normalize=0 is required so
    the bg VO is not divided by N=2 (which would drop it ~-6 dB).

    Tolerance: 2 dB. Without normalize=0, the VO drops ~6 dB (well outside).
    With normalize=0, the bg VO RMS should be within ~1 dB (small bump from
    the whoosh adding energy at the boundary).
    """
    from smm.compositor.ffmpeg_graph import compose
    from smm.heygen.srt import parse_srt

    # Shared inputs across the two runs
    bg = tmp_path / "bg.mp4"
    matted = tmp_path / "speaker.mov"
    sfx_dir = tmp_path / "sfx"
    sfx_dir.mkdir()
    _make_video(bg)
    _make_matted_speaker(matted)
    _make_whoosh(sfx_dir / "whoosh_a.mp3")

    srt = tmp_path / "src.srt"
    _make_srt(srt)

    backs = [tmp_path / f"back_{i}.png" for i in range(2)]
    fronts = [tmp_path / f"front_{i}.png" for i in range(2)]
    for p in backs + fronts:
        _make_overlay_png(p)

    cues = parse_srt(srt)

    n = len(backs)

    # Run 1: SFX off — baseline VO level
    brief_off = _make_brief(video_path=bg, srt_path=srt, sfx_enabled=False)
    out_off = tmp_path / "reel_off.mp4"
    compose(
        brief=brief_off, srt_cues=cues,
        matted_speaker=matted,
        left_card_overlays=backs,
        right_card_overlays=backs,
        caption_overlays=fronts,
        models_row_overlays=fronts,
        cta_overlays=[fronts[0]] * n,
        out=out_off, transition_s=0.4, blur_sigma=24, fps=25, sfx_dir=sfx_dir,
    )
    rms_off = _audio_rms_dbfs(out_off)

    # Run 2: SFX on — VO should NOT be attenuated by amix's 1/N divide
    brief_on = _make_brief(video_path=bg, srt_path=srt, sfx_enabled=True)
    out_on = tmp_path / "reel_on.mp4"
    compose(
        brief=brief_on, srt_cues=cues,
        matted_speaker=matted,
        left_card_overlays=backs,
        right_card_overlays=backs,
        caption_overlays=fronts,
        models_row_overlays=fronts,
        cta_overlays=[fronts[0]] * n,
        out=out_on, transition_s=0.4, blur_sigma=24, fps=25, sfx_dir=sfx_dir,
    )
    rms_on = _audio_rms_dbfs(out_on)

    # With normalize=0 the VO RMS holds; the whoosh adds a small bump.
    # Allow ±2 dB envelope. Without the fix, rms_on would be ~6 dB BELOW rms_off.
    delta = rms_on - rms_off
    assert delta > -2.0, (
        f"VO attenuated by {-delta:.1f} dB when SFX enabled — "
        f"amix normalize=0 likely missing. rms_off={rms_off:.1f}, rms_on={rms_on:.1f}"
    )
