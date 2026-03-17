from __future__ import annotations

from pathlib import Path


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
