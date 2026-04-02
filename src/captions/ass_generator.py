from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, ClassVar

if TYPE_CHECKING:
    from src.voiceover.elevenlabs_tts import WordTimestamp


@dataclass
class CaptionStyle:
    font_name: str = "Montserrat Bold"
    font_size: int = 58
    primary_color: str = "&H00FFFFFF"
    highlight_color: str | None = None
    outline_color: str = "&H00000000"
    back_color: str = "&H00000000"
    outline_width: int = 3
    border_style: int = 1
    shadow_depth: int = 0
    bold: int = 0
    position: str = "center"
    margin_v: int = 0
    margin_l: int = 60
    margin_r: int = 60
    animation: str = "word"

    BOLD_WHITE: ClassVar[CaptionStyle]
    YELLOW_HIGHLIGHT: ClassVar[CaptionStyle]
    MINIMAL_CLEAN: ClassVar[CaptionStyle]
    WORD_HIGHLIGHT: ClassVar[CaptionStyle]
    BIG_CENTER_WHITE: ClassVar[CaptionStyle]
    BIG_CENTER_YELLOW: ClassVar[CaptionStyle]
    BIG_CENTER_HIGHLIGHT: ClassVar[CaptionStyle]
    TIKTOK_CLASSIC: ClassVar[CaptionStyle]
    REELS_BOLD: ClassVar[CaptionStyle]
    NEON_POP: ClassVar[CaptionStyle]
    MINIMAL_DARK: ClassVar[CaptionStyle]
    SUBTITLE_BAR: ClassVar[CaptionStyle]


# Available fonts for caption rendering (cross-platform safe choices first)
CAPTION_FONTS: dict[str, str] = {
    "Montserrat Bold": "Montserrat Bold",
    "Arial Black": "Arial Black",
    "Impact": "Impact",
    "Helvetica Neue": "Helvetica Neue",
    "Futura": "Futura",
    "Avenir Heavy": "Avenir Heavy",
    "Avenir Next Heavy": "Avenir Next Heavy",
    "Arial": "Arial",
    "Trebuchet MS": "Trebuchet MS",
    "Georgia": "Georgia",
    "Verdana": "Verdana",
}

CaptionStyle.BOLD_WHITE = CaptionStyle()
CaptionStyle.YELLOW_HIGHLIGHT = CaptionStyle(
    primary_color="&H0000FFFF",
    outline_width=4,
    font_size=62,
)
CaptionStyle.MINIMAL_CLEAN = CaptionStyle(
    font_size=44,
    outline_width=0,
    shadow_depth=0,
    position="bottom",
    margin_v=350,
)
CaptionStyle.WORD_HIGHLIGHT = CaptionStyle(
    highlight_color="&H0000FFFF",
    outline_width=4,
)
CaptionStyle.BIG_CENTER_WHITE = CaptionStyle(
    font_size=72, outline_width=4, bold=-1,
)
CaptionStyle.BIG_CENTER_YELLOW = CaptionStyle(
    font_size=72, primary_color="&H0000FFFF",
    outline_width=4, bold=-1,
)
CaptionStyle.BIG_CENTER_HIGHLIGHT = CaptionStyle(
    font_size=72, highlight_color="&H0000FFFF",
    outline_width=4, bold=-1,
)
CaptionStyle.TIKTOK_CLASSIC = CaptionStyle(
    font_size=52, outline_width=0, border_style=3,
    back_color="&H80000000",
    position="bottom", margin_v=350,
)
CaptionStyle.REELS_BOLD = CaptionStyle(
    font_size=62, outline_width=3, shadow_depth=4, bold=-1,
)
CaptionStyle.NEON_POP = CaptionStyle(
    font_size=58, primary_color="&H00FFFF00", highlight_color="&H00FF00FF",
    outline_width=3,
)
CaptionStyle.MINIMAL_DARK = CaptionStyle(
    font_size=42, primary_color="&H00404040", outline_width=0,
    border_style=3, back_color="&H80FFFFFF",
    position="bottom", margin_v=350,
)
CaptionStyle.SUBTITLE_BAR = CaptionStyle(
    font_size=48, outline_width=0, border_style=3, back_color="&H00333333",
    position="bottom", margin_v=350,
)

CAPTION_PRESETS: dict[str, CaptionStyle] = {
    "bold_white": CaptionStyle.BOLD_WHITE,
    "yellow_highlight": CaptionStyle.YELLOW_HIGHLIGHT,
    "minimal_clean": CaptionStyle.MINIMAL_CLEAN,
    "word_highlight": CaptionStyle.WORD_HIGHLIGHT,
    "big_center_white": CaptionStyle.BIG_CENTER_WHITE,
    "big_center_yellow": CaptionStyle.BIG_CENTER_YELLOW,
    "big_center_highlight": CaptionStyle.BIG_CENTER_HIGHLIGHT,
    "tiktok_classic": CaptionStyle.TIKTOK_CLASSIC,
    "reels_bold": CaptionStyle.REELS_BOLD,
    "neon_pop": CaptionStyle.NEON_POP,
    "minimal_dark": CaptionStyle.MINIMAL_DARK,
    "subtitle_bar": CaptionStyle.SUBTITLE_BAR,
}

# Safe zones for 1080x1920 vertical video (TikTok/Meta/Reels)
SAFE_ZONE = {
    "top": 150,      # px from top edge (status bar, platform UI)
    "bottom": 350,   # px from bottom edge (engagement buttons, swipe zone)
    "left": 60,      # px from left edge
    "right": 60,     # px from right edge
}


def rgb_hex_to_ass(hex_color: str) -> str:
    """Convert '#RRGGBB' to ASS '&H00BBGGRR' format (alpha=00, opaque)."""
    hex_color = hex_color.lstrip("#").upper()
    if len(hex_color) != 6:
        raise ValueError(f"Expected 6-char hex color, got: '{hex_color}'")
    r, g, b = hex_color[0:2], hex_color[2:4], hex_color[4:6]
    return f"&H00{b}{g}{r}"


def ass_to_rgb_hex(ass_color: str) -> str:
    """Convert ASS '&HAABBGGRR' to '#RRGGBB' format (alpha stripped)."""
    inner = ass_color.upper().replace("&H", "").replace("&", "")
    if len(inner) != 8:
        raise ValueError(f"Expected 8-char ASS color body, got: '{inner}' from '{ass_color}'")
    # inner is AABBGGRR — skip alpha (first 2 chars)
    bb, gg, rr = inner[2:4], inner[4:6], inner[6:8]
    return f"#{rr}{gg}{bb}"


def _group_words(
    word_timestamps: list[WordTimestamp],
    max_words: int = 4,
) -> list[list[WordTimestamp]]:
    groups: list[list[WordTimestamp]] = []
    for i in range(0, len(word_timestamps), max_words):
        groups.append(word_timestamps[i : i + max_words])
    return groups


def _format_ass_time(ms: int) -> str:
    total_cs = ms // 10
    cc = total_cs % 100
    ss = (ms // 1000) % 60
    mm = (ms // 60000) % 60
    hh = ms // 3600000
    return f"{hh}:{mm:02d}:{ss:02d}.{cc:02d}"


def _position_to_alignment(position: str) -> int:
    mapping = {"bottom": 2, "center": 5, "top": 8}
    if position not in mapping:
        raise ValueError(f"Unknown position: {position!r}. Use 'bottom', 'center', or 'top'.")
    return mapping[position]


class CaptionGenerator:
    def generate(
        self,
        word_timestamps: list[WordTimestamp],
        style: CaptionStyle | None = None,
    ) -> str:
        if style is None:
            style = CaptionStyle.BOLD_WHITE

        alignment = _position_to_alignment(style.position)
        groups = _group_words(word_timestamps)

        # ASS karaoke: PrimaryColour = after timing, SecondaryColour = before timing
        if style.highlight_color is not None:
            ass_primary = style.highlight_color
            ass_secondary = style.primary_color
        else:
            ass_primary = style.primary_color
            ass_secondary = style.primary_color

        lines: list[str] = []

        # [Script Info]
        lines.append("[Script Info]")
        lines.append("Title: Creative Pipeline Captions")
        lines.append("ScriptType: v4.00+")
        lines.append("PlayResX: 1080")
        lines.append("PlayResY: 1920")
        lines.append("")

        # [V4+ Styles]
        lines.append("[V4+ Styles]")
        lines.append(
            "Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, "
            "OutlineColour, BackColour, Bold, Italic, Underline, StrikeOut, "
            "ScaleX, ScaleY, Spacing, Angle, BorderStyle, Outline, Shadow, "
            "Alignment, MarginL, MarginR, MarginV, Encoding"
        )
        lines.append(
            f"Style: Default,{style.font_name},{style.font_size},"
            f"{ass_primary},{ass_secondary},"
            f"{style.outline_color},{style.back_color},"
            f"{style.bold},0,0,0,100,100,0,0,{style.border_style},"
            f"{style.outline_width},{style.shadow_depth},{alignment},"
            f"{style.margin_l},{style.margin_r},{style.margin_v},1"
        )
        lines.append("")

        # [Events]
        lines.append("[Events]")
        lines.append("Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text")

        for group in groups:
            start = _format_ass_time(group[0].start_ms)
            end = _format_ass_time(group[-1].end_ms)

            if style.animation == "word":
                text_parts = []
                for wt in group:
                    duration_cs = (wt.end_ms - wt.start_ms) // 10
                    text_parts.append(f"{{\\k{duration_cs}}}{wt.word}")
                text = " ".join(text_parts)
            else:
                text = " ".join(wt.word for wt in group)

            lines.append(f"Dialogue: 0,{start},{end},Default,,0,0,0,,{text}")

        return "\n".join(lines) + "\n"

    def save(self, ass_content: str, output_path: Path) -> Path:
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text(ass_content, encoding="utf-8")
        return output_path
