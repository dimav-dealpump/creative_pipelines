"""Tests for src/ffmpeg/audio_mixer.py — transition audio mixing."""
from __future__ import annotations

import pytest

from src.ffmpeg.transitions import TransitionEffect, TransitionType


def test_offset_calculation():
    """Offsets must match composer's accumulation logic."""
    from src.ffmpeg.audio_mixer import AudioMixer

    mixer = AudioMixer()
    durations = [5.0, 3.0, 4.0]
    transitions = [
        TransitionEffect(name=TransitionType.FADE, duration=1.0),
        TransitionEffect(name=TransitionType.FADE, duration=0.5),
    ]
    offsets = mixer._calculate_offsets(durations, transitions)
    assert offsets == pytest.approx([4.0, 6.5])


def test_offset_calculation_with_none():
    """NONE transitions (hard cuts) don't subtract duration."""
    from src.ffmpeg.audio_mixer import AudioMixer

    mixer = AudioMixer()
    durations = [5.0, 3.0, 4.0]
    transitions = [
        TransitionEffect(name=TransitionType.NONE, duration=0.5),
        TransitionEffect(name=TransitionType.FADE, duration=0.5),
    ]
    offsets = mixer._calculate_offsets(durations, transitions)
    assert offsets == pytest.approx([5.0, 7.5])


def test_sfx_expansion_single(tmp_path):
    """Single SFX file is expanded to N copies."""
    from src.ffmpeg.audio_mixer import AudioMixer

    mixer = AudioMixer()
    sfx = tmp_path / "whoosh.mp3"
    sfx.touch()
    result = mixer._expand_sfx_paths([sfx], num_transitions=3)
    assert result == [sfx, sfx, sfx]


def test_sfx_expansion_multi(tmp_path):
    """N SFX files passed through as-is."""
    from src.ffmpeg.audio_mixer import AudioMixer

    mixer = AudioMixer()
    sfx = [tmp_path / f"sfx_{i}.mp3" for i in range(3)]
    for s in sfx:
        s.touch()
    result = mixer._expand_sfx_paths(sfx, num_transitions=3)
    assert result == sfx


def test_sfx_count_mismatch(tmp_path):
    """N SFX files where N != transition count raises ValueError."""
    from src.ffmpeg.audio_mixer import AudioMixer

    mixer = AudioMixer()
    sfx = [tmp_path / f"sfx_{i}.mp3" for i in range(2)]
    for s in sfx:
        s.touch()
    with pytest.raises(ValueError, match="transition count"):
        mixer._expand_sfx_paths(sfx, num_transitions=3)


import subprocess
import shutil
from pathlib import Path
from tests.conftest import requires_ffmpeg


def _make_sfx_with_silence(path: Path, tone_duration: float = 1.0, silence_duration: float = 1.0) -> Path:
    """Generate an audio file: sine tone followed by silence."""
    total = tone_duration + silence_duration
    subprocess.run(
        [
            "ffmpeg", "-y",
            "-f", "lavfi", "-i",
            f"sine=frequency=440:duration={tone_duration}",
            "-f", "lavfi", "-i",
            f"anullsrc=r=44100:cl=mono",
            "-filter_complex",
            f"[0][1]concat=n=2:v=0:a=1[out]",
            "-map", "[out]",
            "-t", str(total),
            "-c:a", "libmp3lame",
            str(path),
        ],
        capture_output=True, check=True,
    )
    return path


@requires_ffmpeg
def test_trim_silence(tmp_path):
    """SFX with trailing silence should be trimmed shorter."""
    from src.ffmpeg.audio_mixer import AudioMixer

    sfx = _make_sfx_with_silence(tmp_path / "sfx.mp3", tone_duration=1.0, silence_duration=1.0)
    mixer = AudioMixer()

    original_dur = mixer._get_audio_duration(sfx)
    trimmed = mixer._trim_silence(sfx, tmp_path / "trimmed.mp3")
    trimmed_dur = mixer._get_audio_duration(trimmed)

    assert trimmed.exists()
    assert trimmed_dur < original_dur
    assert 0.5 < trimmed_dur < 1.5


@requires_ffmpeg
def test_time_stretch(tmp_path):
    """1s SFX stretched to 1.5s target should produce ~1.5s output."""
    from src.ffmpeg.audio_mixer import AudioMixer

    sfx = tmp_path / "tone.mp3"
    subprocess.run(
        [
            "ffmpeg", "-y", "-f", "lavfi", "-i",
            "sine=frequency=440:duration=1.0",
            "-c:a", "libmp3lame", str(sfx),
        ],
        capture_output=True, check=True,
    )

    mixer = AudioMixer()
    stretched = mixer._time_stretch(sfx, target_duration=1.5, output=tmp_path / "stretched.mp3")

    assert stretched is not None
    dur = mixer._get_audio_duration(stretched)
    assert 1.3 < dur < 1.7


def test_atempo_ratio_in_range():
    """Ratio within 0.5–2.0 should not be rejected."""
    from src.ffmpeg.audio_mixer import ATEMPO_MIN, ATEMPO_MAX

    assert ATEMPO_MIN == 0.5
    assert ATEMPO_MAX == 2.0


def test_atempo_ratio_out_of_range(tmp_path, capsys):
    """Ratio outside 0.5–2.0 should return None and warn."""
    from src.ffmpeg.audio_mixer import AudioMixer

    sfx = tmp_path / "tone.mp3"
    sfx.write_bytes(b"fake")

    mixer = AudioMixer()
    from unittest.mock import patch
    with patch.object(mixer, "_get_audio_duration", return_value=1.0):
        result = mixer._time_stretch(sfx, target_duration=0.3, output=tmp_path / "out.mp3")

    assert result is None
    captured = capsys.readouterr()
    assert "outside" in captured.err.lower() or "ratio" in captured.err.lower()


@requires_ffmpeg
def test_sfx_overlay(tmp_path):
    """2 SFX files positioned at correct offsets produce audio track."""
    from src.ffmpeg.audio_mixer import AudioMixer

    for i, freq in enumerate([440, 880]):
        subprocess.run(
            [
                "ffmpeg", "-y", "-f", "lavfi", "-i",
                f"sine=frequency={freq}:duration=0.5",
                "-c:a", "libmp3lame", str(tmp_path / f"sfx_{i}.mp3"),
            ],
            capture_output=True, check=True,
        )

    mixer = AudioMixer()
    prepared = [tmp_path / "sfx_0.mp3", tmp_path / "sfx_1.mp3"]
    offsets = [2.0, 5.0]
    total_duration = 8.0
    output = tmp_path / "sfx_track.mp3"

    result = mixer._build_sfx_track(prepared, offsets, total_duration, output)

    assert result.exists()
    dur = mixer._get_audio_duration(result)
    assert 7.0 < dur < 9.0


@requires_ffmpeg
def test_sfx_overlay_with_none_entries(tmp_path):
    """None entries (skipped SFX) are excluded from the track."""
    from src.ffmpeg.audio_mixer import AudioMixer

    subprocess.run(
        [
            "ffmpeg", "-y", "-f", "lavfi", "-i",
            "sine=frequency=440:duration=0.5",
            "-c:a", "libmp3lame", str(tmp_path / "sfx_0.mp3"),
        ],
        capture_output=True, check=True,
    )

    mixer = AudioMixer()
    prepared = [tmp_path / "sfx_0.mp3", None]
    offsets = [2.0, 5.0]
    total_duration = 8.0
    output = tmp_path / "sfx_track.mp3"

    result = mixer._build_sfx_track(prepared, offsets, total_duration, output)
    assert result.exists()


from tests.conftest import make_clip


@requires_ffmpeg
def test_clip_audio_crossfade(tmp_path):
    """3 clips with audio → crossfaded track with correct duration."""
    from src.ffmpeg.audio_mixer import AudioMixer

    clip1 = make_clip(tmp_path / "c1.mp4", "blue", duration=3, audio=True)
    clip2 = make_clip(tmp_path / "c2.mp4", "red", duration=3, audio=True)
    clip3 = make_clip(tmp_path / "c3.mp4", "green", duration=3, audio=True)

    transitions = [
        TransitionEffect(name=TransitionType.FADE, duration=1.0),
        TransitionEffect(name=TransitionType.FADE, duration=0.5),
    ]

    mixer = AudioMixer()
    output = tmp_path / "crossfaded.mp3"
    result = mixer._build_clip_audio_track(
        [clip1, clip2, clip3],
        [3.0, 3.0, 3.0],
        transitions,
        output,
    )

    assert result.exists()
    dur = mixer._get_audio_duration(result)
    # 3 + 3 + 3 - 1.0 - 0.5 = 7.5s expected (with tolerance)
    assert 6.5 < dur < 8.5


@requires_ffmpeg
def test_clip_audio_crossfade_no_audio_clip(tmp_path):
    """Clips without audio get silent substitution."""
    from src.ffmpeg.audio_mixer import AudioMixer

    clip1 = make_clip(tmp_path / "c1.mp4", "blue", duration=3, audio=True)
    clip2 = make_clip(tmp_path / "c2.mp4", "red", duration=3, audio=False)

    transitions = [
        TransitionEffect(name=TransitionType.FADE, duration=0.5),
    ]

    mixer = AudioMixer()
    output = tmp_path / "crossfaded.mp3"
    result = mixer._build_clip_audio_track(
        [clip1, clip2],
        [3.0, 3.0],
        transitions,
        output,
    )

    assert result.exists()
    dur = mixer._get_audio_duration(result)
    # 3 + 3 - 0.5 = 5.5s expected
    assert 4.5 < dur < 6.5


@requires_ffmpeg
def test_full_transition_audio(tmp_path):
    """Full mix: SFX + clip audio → video with audio."""
    from src.ffmpeg.audio_mixer import AudioMixer

    clip1 = make_clip(tmp_path / "c1.mp4", "blue", duration=3, audio=True)
    clip2 = make_clip(tmp_path / "c2.mp4", "red", duration=3, audio=True)
    clip3 = make_clip(tmp_path / "c3.mp4", "green", duration=3, audio=True)

    subprocess.run(
        [
            "ffmpeg", "-y",
            "-f", "lavfi", "-i", "color=c=black:s=640x480:d=7.5",
            "-c:v", "libx264", "-pix_fmt", "yuv420p", "-an",
            str(tmp_path / "composed.mp4"),
        ],
        capture_output=True, check=True,
    )

    subprocess.run(
        [
            "ffmpeg", "-y", "-f", "lavfi", "-i",
            "sine=frequency=440:duration=0.8",
            "-c:a", "libmp3lame", str(tmp_path / "whoosh.mp3"),
        ],
        capture_output=True, check=True,
    )

    transitions = [
        TransitionEffect(name=TransitionType.FADE, duration=1.0),
        TransitionEffect(name=TransitionType.FADE, duration=0.5),
    ]

    mixer = AudioMixer()
    output = tmp_path / "output.mp4"
    mixer.mix_transition_audio(
        video=tmp_path / "composed.mp4",
        clip_paths=[clip1, clip2, clip3],
        transitions=transitions,
        clip_durations=[3.0, 3.0, 3.0],
        output=output,
        sfx_paths=[tmp_path / "whoosh.mp3"],
        keep_clip_audio=True,
    )

    assert output.exists()
    from tests.conftest import ffprobe_info
    info = ffprobe_info(output)
    audio_streams = [s for s in info["streams"] if s["codec_type"] == "audio"]
    assert len(audio_streams) > 0


@requires_ffmpeg
def test_sfx_only_no_clip_audio(tmp_path):
    """SFX only (keep_clip_audio=False) → video with SFX audio."""
    from src.ffmpeg.audio_mixer import AudioMixer

    clip1 = make_clip(tmp_path / "c1.mp4", "blue", duration=3, audio=True)
    clip2 = make_clip(tmp_path / "c2.mp4", "red", duration=3, audio=True)

    subprocess.run(
        [
            "ffmpeg", "-y",
            "-f", "lavfi", "-i", "color=c=black:s=640x480:d=5.5",
            "-c:v", "libx264", "-pix_fmt", "yuv420p", "-an",
            str(tmp_path / "composed.mp4"),
        ],
        capture_output=True, check=True,
    )

    subprocess.run(
        [
            "ffmpeg", "-y", "-f", "lavfi", "-i",
            "sine=frequency=880:duration=0.5",
            "-c:a", "libmp3lame", str(tmp_path / "sfx.mp3"),
        ],
        capture_output=True, check=True,
    )

    transitions = [TransitionEffect(name=TransitionType.FADE, duration=0.5)]

    mixer = AudioMixer()
    output = tmp_path / "output.mp4"
    mixer.mix_transition_audio(
        video=tmp_path / "composed.mp4",
        clip_paths=[clip1, clip2],
        transitions=transitions,
        clip_durations=[3.0, 3.0],
        output=output,
        sfx_paths=[tmp_path / "sfx.mp3"],
        keep_clip_audio=False,
    )

    assert output.exists()
    from tests.conftest import ffprobe_info
    info = ffprobe_info(output)
    audio_streams = [s for s in info["streams"] if s["codec_type"] == "audio"]
    assert len(audio_streams) > 0
