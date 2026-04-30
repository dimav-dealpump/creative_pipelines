from pathlib import Path

import pytest

from smm.heygen.srt import (
    SrtCue, parse_srt, cue_range_to_seconds, parse_timestamp,
    SrtParseError,
)

FIXTURE = Path(__file__).parent / "fixtures" / "smm" / "full_sample.srt"


def test_parse_timestamp():
    assert parse_timestamp("00:00:00,000") == 0.0
    assert parse_timestamp("00:00:04,356") == 4.356
    assert parse_timestamp("00:01:30,500") == 90.5


def test_parse_srt_returns_list_of_cues():
    cues = parse_srt(FIXTURE)
    assert len(cues) >= 6
    assert all(isinstance(c, SrtCue) for c in cues)


def test_parse_srt_first_cue_fields():
    cues = parse_srt(FIXTURE)
    c = cues[0]
    assert c.index == 1
    assert c.start_s == 0.0
    assert c.end_s == 4.356
    assert "Red" in c.text
    assert "black" in c.text


def test_parse_srt_indices_are_sequential():
    cues = parse_srt(FIXTURE)
    for i, c in enumerate(cues, start=1):
        assert c.index == i


def test_cue_range_to_seconds_single_cue():
    cues = parse_srt(FIXTURE)
    s, e = cue_range_to_seconds([1, 1], cues)
    assert s == 0.0
    assert e == 4.356


def test_cue_range_to_seconds_span():
    cues = parse_srt(FIXTURE)
    s, e = cue_range_to_seconds([1, 3], cues)
    assert s == 0.0
    assert e == cues[2].end_s


def test_cue_range_invalid_index_raises():
    cues = parse_srt(FIXTURE)
    with pytest.raises(IndexError):
        cue_range_to_seconds([0, 1], cues)
    with pytest.raises(IndexError):
        cue_range_to_seconds([1, 999], cues)


def test_cue_range_inverted_raises():
    cues = parse_srt(FIXTURE)
    with pytest.raises(ValueError):
        cue_range_to_seconds([3, 1], cues)


def test_parse_srt_malformed_raises(tmp_path):
    bad = tmp_path / "bad.srt"
    bad.write_text("not an srt file")
    with pytest.raises(SrtParseError):
        parse_srt(bad)
