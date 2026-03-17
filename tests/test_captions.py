import pytest

from src.captions.ass_generator import _format_ass_time, _position_to_alignment


def test_format_ass_time():
    assert _format_ass_time(0) == "0:00:00.00"
    assert _format_ass_time(1500) == "0:00:01.50"
    assert _format_ass_time(65230) == "0:01:05.23"
    assert _format_ass_time(3661000) == "1:01:01.00"


def test_position_to_alignment_invalid():
    with pytest.raises(ValueError):
        _position_to_alignment("left")
