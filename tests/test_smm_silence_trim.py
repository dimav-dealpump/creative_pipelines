"""Unit tests for src/smm/source_prep/silence_trim.py.

All tests use canned fixtures or monkeypatched subprocess. Real-ffmpeg
integration lives in tests/integration/test_smm_silence_trim_real.py.
"""
from __future__ import annotations

from pathlib import Path

import pytest

from smm.heygen.srt import SrtCue, parse_srt, write_srt
from smm.source_prep.silence_trim import (
    TrimError,
    TrimResult,
    parse_silencedetect_stderr,
)

FIXTURES = Path(__file__).parent / "fixtures" / "smm" / "silence_trim"


# -- silencedetect stderr parser --------------------------------------------

def test_parse_silencedetect_two_regions():
    stderr = (FIXTURES / "silencedetect_two_regions.txt").read_text()
    regions = parse_silencedetect_stderr(stderr, total_duration_s=10.0)
    assert regions == [(4.0, 5.0), (7.5, 8.2)]


def test_parse_silencedetect_no_silence():
    stderr = (FIXTURES / "silencedetect_no_silence.txt").read_text()
    assert parse_silencedetect_stderr(stderr, total_duration_s=10.0) == []


def test_parse_silencedetect_trailing_open_uses_total_duration():
    """silence_start without matching silence_end → silence runs to EOF."""
    stderr = (FIXTURES / "silencedetect_trailing_open.txt").read_text()
    regions = parse_silencedetect_stderr(stderr, total_duration_s=10.0)
    assert regions == [(8.5, 10.0)]


def test_parse_silencedetect_invalid_orders_raise():
    """A silence_end before silence_start is malformed and should raise."""
    bad = (
        "[silencedetect] silence_end: 3.0 | silence_duration: 1.0\n"
        "[silencedetect] silence_start: 5.0\n"
    )
    with pytest.raises(TrimError):
        parse_silencedetect_stderr(bad, total_duration_s=10.0)


def test_parse_silencedetect_handles_scientific_notation():
    """ffmpeg may emit short regions in scientific notation; parser must not truncate."""
    stderr = (
        "[silencedetect] silence_start: 1e-7\n"
        "[silencedetect] silence_end: 0.4 | silence_duration: 0.4\n"
    )
    regions = parse_silencedetect_stderr(stderr, total_duration_s=10.0)
    assert len(regions) == 1
    assert regions[0][0] == pytest.approx(1e-7)
    assert regions[0][1] == pytest.approx(0.4)


def test_parse_silencedetect_trailing_open_past_duration_raises():
    """Trailing silence_start past total_duration_s indicates stale duration; raise."""
    stderr = "[silencedetect] silence_start: 8.5\n"
    with pytest.raises(TrimError, match="past total_duration_s"):
        parse_silencedetect_stderr(stderr, total_duration_s=5.0)


# -- write_srt round-trip ---------------------------------------------------

def test_write_srt_roundtrip(tmp_path):
    cues = [
        SrtCue(index=1, start_s=0.0, end_s=1.5, text="Hello world"),
        SrtCue(index=2, start_s=2.0, end_s=3.25, text="Line two\nwith newline"),
    ]
    out = tmp_path / "out.srt"
    write_srt(cues, out)
    parsed = parse_srt(out)
    assert parsed == cues


def test_write_srt_empty_raises(tmp_path):
    with pytest.raises(ValueError):
        write_srt([], tmp_path / "x.srt")


def test_write_srt_cleans_tmp_on_replace_failure(monkeypatch, tmp_path):
    """If Path.replace fails, the .tmp file must be cleaned up."""
    cues = [SrtCue(index=1, start_s=0.0, end_s=1.0, text="x")]
    out = tmp_path / "out.srt"

    real_replace = Path.replace

    def boom_replace(self, target):
        raise OSError("simulated cross-device move failure")

    monkeypatch.setattr(Path, "replace", boom_replace)
    with pytest.raises(OSError):
        write_srt(cues, out)

    # The .tmp must be gone, and the final path must not exist
    assert not out.exists()
    assert not out.with_suffix(".srt.tmp").exists()


from smm.source_prep.silence_trim import invert_to_speech_regions


# -- speech-region inversion ------------------------------------------------

def test_invert_no_silence_returns_full_range():
    assert invert_to_speech_regions([], 10.0) == [(0.0, 10.0)]


def test_invert_silence_in_middle():
    assert invert_to_speech_regions([(4.0, 5.0)], 10.0) == [
        (0.0, 4.0), (5.0, 10.0),
    ]


def test_invert_silence_at_start():
    assert invert_to_speech_regions([(0.0, 2.0)], 10.0) == [(2.0, 10.0)]


def test_invert_silence_at_end():
    assert invert_to_speech_regions([(8.0, 10.0)], 10.0) == [(0.0, 8.0)]


def test_invert_multiple_silences():
    silences = [(1.0, 2.0), (4.0, 5.0), (7.0, 8.5)]
    assert invert_to_speech_regions(silences, 10.0) == [
        (0.0, 1.0), (2.0, 4.0), (5.0, 7.0), (8.5, 10.0),
    ]


def test_invert_silence_covers_entire_video_returns_empty():
    assert invert_to_speech_regions([(0.0, 10.0)], 10.0) == []


def test_invert_adjacent_silences_merged_implicitly():
    """Adjacent silences (end_a == start_b) collapse the speech gap to empty."""
    # invert([(0, 2), (2, 4)], 10) → [(4, 10)] (the (2, 2) zero-length gap is dropped)
    assert invert_to_speech_regions([(0.0, 2.0), (2.0, 4.0)], 10.0) == [(4.0, 10.0)]


def test_invert_rejects_unsorted_or_overlapping():
    with pytest.raises(TrimError):
        invert_to_speech_regions([(5.0, 6.0), (4.0, 4.5)], 10.0)
    with pytest.raises(TrimError):
        invert_to_speech_regions([(2.0, 5.0), (4.0, 6.0)], 10.0)


def test_invert_rejects_silence_past_duration():
    with pytest.raises(TrimError):
        invert_to_speech_regions([(8.0, 11.0)], 10.0)
