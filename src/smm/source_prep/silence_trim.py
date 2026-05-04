"""Silence-trim transformation for HeyGen-rendered source.mp4 + sidecar SRT.

Public API:
    trim_silence(src_video, src_srt, out_video, out_srt, *, threshold_db,
                 min_silence_s, max_remove_ratio) -> TrimResult

Pipeline:
    1. Probe input duration (ffprobe).
    2. Run ffmpeg silencedetect; parse stderr for [silence_start, silence_end] pairs.
    3. Invert silence regions to speech regions clipped to [0, duration].
    4. Sanity-check: removed_total_s / duration must not exceed max_remove_ratio.
    5. Run ffmpeg select+aselect+concat to emit trimmed mp4.
    6. Re-time SRT cues against the speech regions; drop cues entirely inside
       silence; clip cues that partially overlap.
    7. Write retimed SRT atomically.
"""
from __future__ import annotations

import re
import shutil
import subprocess
from dataclasses import dataclass
from pathlib import Path

from smm.heygen.srt import SrtCue, parse_srt, write_srt


class TrimError(RuntimeError):
    """Raised on silence-trim failures (ffmpeg, no audio, sanity-check fail, malformed stderr)."""


@dataclass(frozen=True)
class TrimResult:
    """Output of trim_silence(). All paths absolute."""

    out_video: Path
    out_srt: Path
    removed_total_s: float
    speech_regions: list[tuple[float, float]]  # in original input timeline
    new_duration_s: float
    dropped_cue_indices: list[int]  # 1-based cue indices dropped (rare for HeyGen)


_FLOAT_RE = r"-?\d+(?:\.\d*)?(?:[eE][+-]?\d+)?"
_SILENCE_START_RE = re.compile(rf"silence_start:\s*({_FLOAT_RE})")
_SILENCE_END_RE = re.compile(rf"silence_end:\s*({_FLOAT_RE})")


def parse_silencedetect_stderr(
    stderr: str, *, total_duration_s: float
) -> list[tuple[float, float]]:
    """Parse ffmpeg `-af silencedetect` stderr into (start, end) tuples.

    A trailing `silence_start` without a matching `silence_end` (silence at
    EOF) is closed at total_duration_s. Raises TrimError if the stream of
    events is malformed (e.g. silence_end before any silence_start).
    """
    events: list[tuple[str, float]] = []
    for line in stderr.splitlines():
        m = _SILENCE_START_RE.search(line)
        if m:
            events.append(("start", float(m.group(1))))
            continue
        m = _SILENCE_END_RE.search(line)
        if m:
            events.append(("end", float(m.group(1))))

    regions: list[tuple[float, float]] = []
    open_start: float | None = None
    for kind, t in events:
        if kind == "start":
            if open_start is not None:
                raise TrimError(
                    f"silencedetect: unexpected silence_start at {t} "
                    f"while previous region (started {open_start}) still open"
                )
            open_start = t
        else:  # "end"
            if open_start is None:
                raise TrimError(
                    f"silencedetect: silence_end at {t} with no preceding silence_start"
                )
            if t < open_start:
                raise TrimError(
                    f"silencedetect: silence_end ({t}) before silence_start ({open_start})"
                )
            regions.append((open_start, t))
            open_start = None

    if open_start is not None:
        # Trailing silence at EOF — close at total duration.
        if open_start > total_duration_s:
            raise TrimError(
                f"silencedetect: trailing silence_start ({open_start}) "
                f"past total_duration_s ({total_duration_s})"
            )
        regions.append((open_start, total_duration_s))
    return regions


def invert_to_speech_regions(
    silence_regions: list[tuple[float, float]],
    total_duration_s: float,
) -> list[tuple[float, float]]:
    """Return [0, total_duration] minus the silence regions.

    silence_regions must be sorted ascending and non-overlapping; raises
    TrimError otherwise. Zero-length speech gaps (adjacent silences) are
    omitted from the output.
    """
    prev_end = 0.0
    for start, end in silence_regions:
        if start < prev_end:
            raise TrimError(
                f"silence regions must be sorted and non-overlapping; "
                f"saw start={start} after previous end={prev_end}"
            )
        if end > total_duration_s + 1e-6:
            raise TrimError(
                f"silence region ({start}, {end}) extends past total_duration_s={total_duration_s}"
            )
        prev_end = end

    result: list[tuple[float, float]] = []
    cursor = 0.0
    for start, end in silence_regions:
        if start > cursor:
            result.append((cursor, start))
        cursor = end
    if cursor < total_duration_s:
        result.append((cursor, total_duration_s))
    return result
