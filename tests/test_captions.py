import pytest

from src.captions.ass_generator import (
    _format_ass_time,
    _position_to_alignment,
    CaptionStyle,
    _group_words,
    CaptionGenerator,
    rgb_hex_to_ass,
    ass_to_rgb_hex,
    SAFE_ZONE,
)
from src.voiceover.elevenlabs_tts import WordTimestamp


def _make_timestamps(n: int) -> list[WordTimestamp]:
    """Create n dummy WordTimestamps spaced 100ms apart."""
    return [
        WordTimestamp(word=f"word{i}", start_ms=i * 100, end_ms=(i + 1) * 100)
        for i in range(n)
    ]


def test_group_words_basic():
    ts = _make_timestamps(10)
    groups = _group_words(ts)
    assert len(groups) == 3
    assert len(groups[0]) == 4
    assert len(groups[1]) == 4
    assert len(groups[2]) == 2


def test_group_words_single():
    ts = _make_timestamps(1)
    groups = _group_words(ts)
    assert len(groups) == 1
    assert len(groups[0]) == 1


def test_group_words_exact_multiple():
    ts = _make_timestamps(8)
    groups = _group_words(ts, max_words=4)
    assert len(groups) == 2
    assert len(groups[0]) == 4
    assert len(groups[1]) == 4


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
    assert style.highlight_color is None
    assert style.outline_color == "&H00000000"
    assert style.outline_width == 3
    assert style.shadow_depth == 0
    assert style.position == "bottom"
    assert style.margin_v == 350
    assert style.animation == "word"


def test_caption_style_presets():
    assert CaptionStyle.BOLD_WHITE.font_name == "Montserrat Bold"
    assert CaptionStyle.BOLD_WHITE.primary_color == "&H00FFFFFF"

    assert CaptionStyle.YELLOW_HIGHLIGHT.primary_color == "&H0000FFFF"
    assert CaptionStyle.YELLOW_HIGHLIGHT.outline_width == 4
    assert CaptionStyle.YELLOW_HIGHLIGHT.position == "bottom"
    assert CaptionStyle.YELLOW_HIGHLIGHT.font_size == 52

    assert CaptionStyle.MINIMAL_CLEAN.outline_width == 0
    assert CaptionStyle.MINIMAL_CLEAN.shadow_depth == 0
    assert CaptionStyle.MINIMAL_CLEAN.font_size == 36
    assert CaptionStyle.MINIMAL_CLEAN.margin_v == 350

    assert CaptionStyle.WORD_HIGHLIGHT.primary_color == "&H00FFFFFF"
    assert CaptionStyle.WORD_HIGHLIGHT.highlight_color == "&H0000FFFF"
    assert CaptionStyle.WORD_HIGHLIGHT.outline_width == 4


def test_generate_valid_ass():
    ts = _make_timestamps(5)
    gen = CaptionGenerator()
    result = gen.generate(ts)
    assert "[Script Info]" in result
    assert "[V4+ Styles]" in result
    assert "[Events]" in result
    assert "Dialogue:" in result


def test_generate_karaoke_tags():
    ts = [
        WordTimestamp(word="Hello", start_ms=0, end_ms=300),
        WordTimestamp(word="world", start_ms=350, end_ms=650),
    ]
    gen = CaptionGenerator()
    result = gen.generate(ts)
    # 300ms = 30 centiseconds
    assert "{\\k30}Hello" in result
    assert "{\\k30}world" in result


def test_generate_custom_style():
    ts = _make_timestamps(2)
    style = CaptionStyle(font_name="Arial", primary_color="&H000000FF")
    gen = CaptionGenerator()
    result = gen.generate(ts, style=style)
    assert "Arial" in result
    assert "&H000000FF" in result


def test_generate_position_center():
    ts = _make_timestamps(2)
    style = CaptionStyle(position="center")
    gen = CaptionGenerator()
    result = gen.generate(ts, style=style)
    # Center = alignment 5, followed by MarginL=0, MarginR=0
    assert ",5,0,0," in result


def test_generate_highlight_color():
    ts = _make_timestamps(2)
    style = CaptionStyle(primary_color="&H00FFFFFF", highlight_color="&H0000FFFF")
    gen = CaptionGenerator()
    result = gen.generate(ts, style=style)
    # PrimaryColour=highlight (yellow), SecondaryColour=primary (white)
    assert "&H0000FFFF,&H00FFFFFF," in result


def test_generate_no_highlight_same_colors():
    ts = _make_timestamps(2)
    style = CaptionStyle(primary_color="&H00FFFFFF")
    gen = CaptionGenerator()
    result = gen.generate(ts, style=style)
    # Both colours should be primary when no highlight set
    assert "&H00FFFFFF,&H00FFFFFF," in result


def test_generate_empty_timestamps():
    gen = CaptionGenerator()
    result = gen.generate([])
    assert "[Script Info]" in result
    assert "[V4+ Styles]" in result
    assert "[Events]" in result
    assert "Dialogue:" not in result


def test_caption_style_new_field_defaults():
    style = CaptionStyle()
    assert style.back_color == "&H00000000"
    assert style.border_style == 1
    assert style.bold == 0
    assert style.margin_l == 0
    assert style.margin_r == 0


def test_caption_style_custom_new_fields():
    style = CaptionStyle(
        back_color="&H80000000",
        border_style=3,
        bold=-1,
        margin_l=60,
        margin_r=60,
    )
    assert style.back_color == "&H80000000"
    assert style.border_style == 3
    assert style.bold == -1
    assert style.margin_l == 60
    assert style.margin_r == 60


def test_generate_border_style_3_in_output():
    ts = _make_timestamps(2)
    style = CaptionStyle(border_style=3, back_color="&H80000000")
    gen = CaptionGenerator()
    result = gen.generate(ts, style=style)
    assert ",3," in result  # border_style=3
    assert "&H80000000" in result  # back_color visible


def test_generate_bold_in_output():
    ts = _make_timestamps(2)
    style = CaptionStyle(bold=-1)
    gen = CaptionGenerator()
    result = gen.generate(ts, style=style)
    assert ",-1,0,0,0," in result  # bold=-1, italic=0, underline=0, strikeout=0


def test_generate_margins_in_output():
    ts = _make_timestamps(2)
    style = CaptionStyle(margin_l=60, margin_r=60, margin_v=0, position="center")
    gen = CaptionGenerator()
    result = gen.generate(ts, style=style)
    assert ",60,60,0," in result


def test_save_writes_file(tmp_path):
    gen = CaptionGenerator()
    content = gen.generate(_make_timestamps(3))
    out = tmp_path / "subs" / "test.ass"
    result = gen.save(content, out)
    assert result == out
    assert out.exists()
    assert out.read_text(encoding="utf-8") == content


class TestColorConversion:
    def test_rgb_to_ass_white(self):
        assert rgb_hex_to_ass("#FFFFFF") == "&H00FFFFFF"

    def test_rgb_to_ass_red(self):
        assert rgb_hex_to_ass("#FF0000") == "&H000000FF"

    def test_rgb_to_ass_green(self):
        assert rgb_hex_to_ass("#00FF00") == "&H0000FF00"

    def test_rgb_to_ass_blue(self):
        assert rgb_hex_to_ass("#0000FF") == "&H00FF0000"

    def test_ass_to_rgb_white(self):
        assert ass_to_rgb_hex("&H00FFFFFF&") == "#FFFFFF"

    def test_ass_to_rgb_red(self):
        assert ass_to_rgb_hex("&H000000FF&") == "#FF0000"

    def test_round_trip(self):
        for hex_color in ("#FF0000", "#00FF00", "#0000FF", "#ABCDEF"):
            assert ass_to_rgb_hex(rgb_hex_to_ass(hex_color)) == hex_color.upper()

    def test_ass_to_rgb_with_alpha(self):
        # Alpha byte is skipped
        assert ass_to_rgb_hex("&H80000000&") == "#000000"

    def test_rgb_to_ass_invalid_short(self):
        with pytest.raises(ValueError):
            rgb_hex_to_ass("#FFF")

    def test_ass_to_rgb_invalid(self):
        with pytest.raises(ValueError):
            ass_to_rgb_hex("invalid")

    def test_ass_to_rgb_lowercase_input(self):
        assert ass_to_rgb_hex("&h00ffffff") == "#FFFFFF"


import re

_ASS_COLOR_RE = re.compile(r"^&H[0-9A-Fa-f]{8}&?$")
_VALID_POSITIONS = {"bottom", "center", "top"}
_NEW_PRESET_KEYS = [
    "big_center_white", "big_center_yellow", "big_center_highlight",
    "tiktok_classic", "reels_bold",
    "neon_pop", "minimal_dark", "subtitle_bar",
]


class TestNewPresets:
    def test_all_new_presets_exist(self):
        from src.captions.ass_generator import CAPTION_PRESETS
        for key in _NEW_PRESET_KEYS:
            assert key in CAPTION_PRESETS, f"Missing preset: {key}"

    def test_total_preset_count(self):
        from src.captions.ass_generator import CAPTION_PRESETS
        assert len(CAPTION_PRESETS) == 12  # 4 existing + 8 new

    def test_all_presets_have_valid_fields(self):
        from src.captions.ass_generator import CAPTION_PRESETS
        for name, style in CAPTION_PRESETS.items():
            assert style.font_size > 0, f"{name}: font_size must be > 0"
            assert style.position in _VALID_POSITIONS, f"{name}: invalid position '{style.position}'"
            assert style.margin_v >= 0, f"{name}: margin_v must be >= 0"
            assert style.margin_l >= 0, f"{name}: margin_l must be >= 0"
            assert style.margin_r >= 0, f"{name}: margin_r must be >= 0"
            assert style.outline_width >= 0, f"{name}: outline_width must be >= 0"
            assert style.border_style in (1, 3), f"{name}: border_style must be 1 or 3"
            assert _ASS_COLOR_RE.match(style.primary_color), f"{name}: invalid primary_color"
            assert _ASS_COLOR_RE.match(style.outline_color), f"{name}: invalid outline_color"
            assert _ASS_COLOR_RE.match(style.back_color), f"{name}: invalid back_color"

    def test_big_center_styles_use_center_position(self):
        from src.captions.ass_generator import CAPTION_PRESETS
        for key in ("big_center_white", "big_center_yellow", "big_center_highlight"):
            assert CAPTION_PRESETS[key].position == "center", f"{key} should be center"

    def test_big_center_styles_have_side_margins(self):
        from src.captions.ass_generator import CAPTION_PRESETS
        for key in ("big_center_white", "big_center_yellow", "big_center_highlight"):
            style = CAPTION_PRESETS[key]
            assert style.margin_l >= 60, f"{key} margin_l too small"
            assert style.margin_r >= 60, f"{key} margin_r too small"

    def test_box_styles_use_border_style_3(self):
        from src.captions.ass_generator import CAPTION_PRESETS
        for key in ("tiktok_classic", "minimal_dark", "subtitle_bar"):
            assert CAPTION_PRESETS[key].border_style == 3, f"{key} should use border_style=3"

    def test_big_center_highlight_has_highlight_color(self):
        from src.captions.ass_generator import CAPTION_PRESETS
        style = CAPTION_PRESETS["big_center_highlight"]
        assert style.highlight_color is not None
        assert _ASS_COLOR_RE.match(style.highlight_color)


def test_generate_big_center_white_ass_output():
    ts = _make_timestamps(3)
    gen = CaptionGenerator()
    result = gen.generate(ts, style=CaptionStyle.BIG_CENTER_WHITE)
    assert ",64," in result  # font_size
    assert ",5," in result   # alignment (center)
    assert ",-1," in result  # bold
    assert ",60,60,0," in result  # margin_l, margin_r, margin_v


def test_generate_tiktok_classic_ass_output():
    ts = _make_timestamps(3)
    gen = CaptionGenerator()
    result = gen.generate(ts, style=CaptionStyle.TIKTOK_CLASSIC)
    assert ",3," in result  # border_style
    assert "&H80000000" in result  # back_color


class TestCaptionStylePipelineAcceptance:
    """Verify CreativeBrief accepts both string and CaptionStyle for caption_style."""

    def test_creative_brief_accepts_string(self):
        from src.pipeline.brief_processor import CreativeBrief
        brief = CreativeBrief(hook_text="Test hook", caption_style="bold_white")
        assert brief.caption_style == "bold_white"

    def test_creative_brief_accepts_caption_style_object(self):
        from src.pipeline.brief_processor import CreativeBrief
        style = CaptionStyle(font_size=72, position="center")
        brief = CreativeBrief(hook_text="Test hook", caption_style=style)
        assert isinstance(brief.caption_style, CaptionStyle)
        assert brief.caption_style.font_size == 72


class TestSafeZone:
    def test_safe_zone_keys(self):
        assert set(SAFE_ZONE.keys()) == {"top", "bottom", "left", "right"}

    def test_safe_zone_positive_values(self):
        for key, val in SAFE_ZONE.items():
            assert isinstance(val, int) and val > 0, f"SAFE_ZONE[{key}] must be positive int"
