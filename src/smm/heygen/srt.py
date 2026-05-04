"""SRT subtitle parser used by the compositor and HeyGen client.

Cue indices are 1-based to match SRT convention. `cue_range` in the Brief
is `[start_idx, end_idx]` inclusive.
"""
from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class SrtCue:
    index: int
    start_s: float
    end_s: float
    text: str


class SrtParseError(ValueError):
    """Raised when an SRT file cannot be parsed."""


_TS_RE = re.compile(r"^(\d{2}):(\d{2}):(\d{2}),(\d{3})$")
_RANGE_RE = re.compile(
    r"^(\d{2}:\d{2}:\d{2},\d{3})\s*-->\s*(\d{2}:\d{2}:\d{2},\d{3})\s*$"
)


def parse_timestamp(s: str) -> float:
    """`HH:MM:SS,mmm` → seconds."""
    m = _TS_RE.match(s.strip())
    if not m:
        raise SrtParseError(f"bad timestamp: {s!r}")
    h, mm, ss, ms = (int(x) for x in m.groups())
    return h * 3600 + mm * 60 + ss + ms / 1000.0


def parse_srt(path: Path) -> list[SrtCue]:
    """Parse a UTF-8 SRT file into a list of SrtCue, in source order."""
    text = Path(path).read_text(encoding="utf-8-sig").replace("\r\n", "\n")
    blocks = [b.strip() for b in text.split("\n\n") if b.strip()]
    if not blocks:
        raise SrtParseError(f"empty SRT: {path}")
    cues: list[SrtCue] = []
    for b in blocks:
        lines = b.split("\n")
        if len(lines) < 2:
            raise SrtParseError(f"malformed SRT block (need index + time range): {b!r}")
        try:
            idx = int(lines[0].strip())
        except ValueError as e:
            raise SrtParseError(f"bad cue index in {b!r}: {e}") from e
        rng = _RANGE_RE.match(lines[1])
        if not rng:
            raise SrtParseError(f"bad time range in cue {idx}: {lines[1]!r}")
        s = parse_timestamp(rng.group(1))
        e = parse_timestamp(rng.group(2))
        if e < s:
            raise SrtParseError(f"cue {idx}: end ({e}s) before start ({s}s)")
        body = "\n".join(lines[2:]).strip() if len(lines) > 2 else ""
        cues.append(SrtCue(index=idx, start_s=s, end_s=e, text=body))
    return cues


def cue_range_to_seconds(
    cue_range: list[int] | tuple[int, int],
    cues: list[SrtCue],
) -> tuple[float, float]:
    """`[start_idx, end_idx]` (1-based, inclusive) → (t0, t1) seconds."""
    if len(cue_range) != 2:
        raise ValueError(f"cue_range must be [start, end]; got {cue_range!r}")
    a, b = cue_range
    if a > b:
        raise ValueError(f"cue_range start ({a}) > end ({b})")
    if a < 1 or b > len(cues):
        raise IndexError(
            f"cue_range {cue_range} outside [1, {len(cues)}]"
        )
    return cues[a - 1].start_s, cues[b - 1].end_s


def _format_timestamp(t_s: float) -> str:
    """Seconds → `HH:MM:SS,mmm`. Negative times raise ValueError."""
    if t_s < 0:
        raise ValueError(f"timestamp must be non-negative, got {t_s}")
    total_ms = round(t_s * 1000)
    h, rem = divmod(total_ms, 3600 * 1000)
    m, rem = divmod(rem, 60 * 1000)
    s, ms = divmod(rem, 1000)
    return f"{h:02d}:{m:02d}:{s:02d},{ms:03d}"


def write_srt(cues: list[SrtCue], path: Path) -> None:
    """Serialize cues to UTF-8 SRT at `path`. Atomic via .tmp + replace.

    Cue indices are written as-is (1-based by convention). Empty cue list raises.
    """
    if not cues:
        raise ValueError("write_srt: cues must be non-empty")
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    blocks: list[str] = []
    for c in cues:
        if c.end_s < c.start_s:
            raise ValueError(
                f"cue {c.index}: end ({c.end_s}) before start ({c.start_s})"
            )
        blocks.append(
            f"{c.index}\n"
            f"{_format_timestamp(c.start_s)} --> {_format_timestamp(c.end_s)}\n"
            f"{c.text}\n"
        )
    tmp = path.with_suffix(path.suffix + ".tmp")
    try:
        tmp.write_text("\n".join(blocks), encoding="utf-8")
        tmp.replace(path)
    except OSError:
        if tmp.exists():
            try:
                tmp.unlink()
            except OSError:
                pass
        raise
