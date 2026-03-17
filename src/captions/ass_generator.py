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
