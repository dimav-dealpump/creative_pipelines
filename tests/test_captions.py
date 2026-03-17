import pytest

from src.captions.ass_generator import _format_ass_time, _position_to_alignment, CaptionStyle


def test_format_ass_time():
    assert _format_ass_time(0) == "0:00:00.00"
    assert _format_ass_time(1500) == "0:00:01.50"
    assert _format_ass_time(65230) == "0:01:05.23"
    assert _format_ass_time(3661000) == "1:01:01.00"


def test_position_to_alignment_invalid():
    with pytest.raises(ValueError):
        _position_to_alignment("left")


def test_caption_style_defaults():
    style = CaptionStyle()
    assert style.font_name == "Montserrat Bold"
    assert style.font_size == 48
    assert style.primary_color == "&H00FFFFFF"
    assert style.outline_color == "&H00000000"
    assert style.outline_width == 3
    assert style.shadow_depth == 0
    assert style.position == "bottom"
    assert style.margin_v == 60
    assert style.animation == "word"


def test_caption_style_presets():
    assert CaptionStyle.BOLD_WHITE.font_name == "Montserrat Bold"
    assert CaptionStyle.BOLD_WHITE.primary_color == "&H00FFFFFF"

    assert CaptionStyle.YELLOW_HIGHLIGHT.primary_color == "&H0000FFFF"
    assert CaptionStyle.YELLOW_HIGHLIGHT.outline_width == 4
    assert CaptionStyle.YELLOW_HIGHLIGHT.position == "center"
    assert CaptionStyle.YELLOW_HIGHLIGHT.font_size == 52

    assert CaptionStyle.MINIMAL_CLEAN.outline_width == 0
    assert CaptionStyle.MINIMAL_CLEAN.shadow_depth == 0
    assert CaptionStyle.MINIMAL_CLEAN.font_size == 36
    assert CaptionStyle.MINIMAL_CLEAN.margin_v == 40
