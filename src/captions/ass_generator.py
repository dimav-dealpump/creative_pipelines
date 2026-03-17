from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, ClassVar

if TYPE_CHECKING:
    from src.voiceover.elevenlabs_tts import WordTimestamp


@dataclass
class CaptionStyle:
    font_name: str = "Montserrat Bold"
    font_size: int = 48
    primary_color: str = "&H00FFFFFF"
    outline_color: str = "&H00000000"
    outline_width: int = 3
    shadow_depth: int = 0
    position: str = "bottom"
    margin_v: int = 60
    animation: str = "word"

    BOLD_WHITE: ClassVar[CaptionStyle]
    YELLOW_HIGHLIGHT: ClassVar[CaptionStyle]
    MINIMAL_CLEAN: ClassVar[CaptionStyle]


CaptionStyle.BOLD_WHITE = CaptionStyle()
CaptionStyle.YELLOW_HIGHLIGHT = CaptionStyle(
    primary_color="&H0000FFFF",
    outline_width=4,
    position="center",
    font_size=52,
)
CaptionStyle.MINIMAL_CLEAN = CaptionStyle(
    font_size=36,
    outline_width=0,
    shadow_depth=0,
    margin_v=40,
)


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
            f"{style.primary_color},{style.primary_color},"
            f"{style.outline_color},&H00000000,"
            f"0,0,0,0,100,100,0,0,1,"
            f"{style.outline_width},{style.shadow_depth},{alignment},"
            f"0,0,{style.margin_v},1"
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
                    duration_cs = int((wt.end_ms - wt.start_ms) / 10)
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
