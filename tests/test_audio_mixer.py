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
