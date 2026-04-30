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


def test_parse_srt_inverted_timestamp_raises(tmp_path):
    bad = tmp_path / "inverted.srt"
    bad.write_text(
        "1\n00:00:05,000 --> 00:00:02,000\nweird\n"
    )
    with pytest.raises(SrtParseError) as exc:
        parse_srt(bad)
    assert "before start" in str(exc.value)


def test_parse_srt_empty_body_allowed(tmp_path):
    f = tmp_path / "empty_body.srt"
    f.write_text(
        "1\n00:00:00,000 --> 00:00:01,000\n\n"
        "2\n00:00:01,000 --> 00:00:02,000\nhello\n"
    )
    cues = parse_srt(f)
    assert len(cues) == 2
    assert cues[0].text == ""
    assert cues[1].text == "hello"


def test_parse_srt_handles_crlf(tmp_path):
    f = tmp_path / "crlf.srt"
    # Write CRLF line endings explicitly
    f.write_bytes(
        b"1\r\n00:00:00,000 --> 00:00:01,000\r\nhello\r\n"
        b"\r\n"
        b"2\r\n00:00:01,000 --> 00:00:02,000\r\nworld\r\n"
    )
    cues = parse_srt(f)
    assert len(cues) == 2
    assert cues[0].text == "hello"
    assert cues[1].text == "world"


def test_parse_srt_handles_bom(tmp_path):
    f = tmp_path / "bom.srt"
    # Write with UTF-8 BOM
    f.write_bytes(
        b"\xef\xbb\xbf"
        b"1\n00:00:00,000 --> 00:00:01,000\nhi\n"
    )
    cues = parse_srt(f)
    assert len(cues) == 1
    assert cues[0].index == 1   # BOM did NOT bleed into the index field
    assert cues[0].text == "hi"


def test_parse_srt_multiline_body(tmp_path):
    f = tmp_path / "multi.srt"
    f.write_text(
        "1\n00:00:00,000 --> 00:00:02,000\nline one\nline two\nline three\n"
    )
    cues = parse_srt(f)
    assert cues[0].text == "line one\nline two\nline three"
