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
