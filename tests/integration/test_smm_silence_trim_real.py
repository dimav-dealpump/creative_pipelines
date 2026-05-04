"""Real-ffmpeg integration smoke for silence_trim.

Generates a 10s MP4 fixture in tmp_path via ffmpeg lavfi:
    [0, 4)    sine 440Hz at lavfi default amplitude (~-9 dBFS RMS, well above -30 dB threshold)
    [4, 5)    silence (anullsrc)
    [5, 10)   sine 440Hz

Pairs with a hand-written SRT that places one cue in each speech region.
Asserts trim_silence produces ~9s output with cues correctly re-timed.

Gated behind RUN_FFMPEG=1 because lavfi generation + two ffmpeg passes take
2-4 seconds and require ffmpeg/ffprobe on PATH.
"""
from __future__ import annotations

import os
import shutil
import subprocess
from pathlib import Path

import pytest

requires_ffmpeg = pytest.mark.skipif(
    os.environ.get("RUN_FFMPEG") != "1"
    or shutil.which("ffmpeg") is None
    or shutil.which("ffprobe") is None,
    reason="set RUN_FFMPEG=1 and ensure ffmpeg+ffprobe on PATH",
)


def _make_fixture(tmp_path: Path) -> tuple[Path, Path]:
    """Generate src.mp4 + src.srt with known speech / silence regions."""
    src_video = tmp_path / "src.mp4"
    src_srt = tmp_path / "src.srt"

    # 4s tone, 1s silence, 5s tone via the concat audio filter; black video
    # of matching duration via the color source. Single ffmpeg invocation.
    cmd = [
        "ffmpeg", "-y", "-hide_banner", "-loglevel", "error",
        "-filter_complex",
        "sine=frequency=440:sample_rate=44100:duration=4[a0];"
        "anullsrc=r=44100:cl=mono:duration=1[a1];"
        "sine=frequency=440:sample_rate=44100:duration=5[a2];"
        "[a0][a1][a2]concat=n=3:v=0:a=1[aout];"
        "color=c=black:s=320x240:r=25:d=10[vout]",
        "-map", "[vout]", "-map", "[aout]",
        "-c:v", "libx264", "-pix_fmt", "yuv420p", "-c:a", "aac", "-shortest",
        str(src_video),
    ]
    subprocess.run(cmd, check=True, capture_output=True, text=True, timeout=60)

    src_srt.write_text(
        "1\n00:00:00,500 --> 00:00:03,500\nFirst phrase\n\n"
        "2\n00:00:06,000 --> 00:00:09,000\nSecond phrase\n",
        encoding="utf-8",
    )
    return src_video, src_srt


@requires_ffmpeg
def test_trim_silence_real_ffmpeg(tmp_path):
    from smm.heygen.srt import parse_srt
    from smm.source_prep.silence_trim import TrimResult, trim_silence

    src_video, src_srt = _make_fixture(tmp_path)
    out_video = tmp_path / "trimmed.mp4"
    out_srt = tmp_path / "retimed.srt"

    result = trim_silence(
        src_video, src_srt, out_video, out_srt,
        threshold_db=-30.0, min_silence_s=0.4,
    )

    assert isinstance(result, TrimResult)
    # ~1s of silence removed (exact value within ±0.1 s due to silencedetect granularity)
    assert 0.7 <= result.removed_total_s <= 1.3, result.removed_total_s
    # New duration ~9s
    assert 8.5 <= result.new_duration_s <= 9.5, result.new_duration_s
    # Output files exist and are non-trivial
    assert out_video.is_file() and out_video.stat().st_size > 1000
    assert out_srt.is_file() and out_srt.stat().st_size > 0
    # Cues re-timed: cue 2 should now start ~5.0s (was 6.0s, 1s silence removed before it)
    cues = parse_srt(out_srt)
    assert [c.index for c in cues] == [1, 2]
    assert cues[0].start_s == pytest.approx(0.5, abs=0.2)
    assert 4.7 <= cues[1].start_s <= 5.3, cues[1].start_s
    # No cues dropped (both phrases sit in speech regions)
    assert result.dropped_cue_indices == []
