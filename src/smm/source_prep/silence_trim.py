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


def _shift_to_new_timeline(t_s: float, speech_regions: list[tuple[float, float]]) -> float | None:
    """Map an original-timeline timestamp into the trimmed timeline.

    Returns None if t_s falls inside a silence region (no speech region contains it).
    Otherwise returns t_s minus the cumulative silence before t_s.
    """
    cumulative_speech = 0.0
    for start, end in speech_regions:
        if t_s < start:
            return None  # t_s is in the silence between previous and this region
        if t_s <= end:
            return cumulative_speech + (t_s - start)
        cumulative_speech += end - start
    # t_s is past the last speech region (in trailing silence)
    return None


def retime_cues(
    cues: list[SrtCue],
    speech_regions: list[tuple[float, float]],
) -> tuple[list[SrtCue], list[int]]:
    """Re-time cues onto the trimmed timeline; drop cues fully inside silence.

    Cues partially overlapping silence are clipped: start advances to the next
    speech region's start, end retreats to the previous speech region's end.
    Surviving cues keep their original 1-based indices (the extractor's
    cue_range contract depends on stable indexing).

    Returns (retimed_cues_in_order, dropped_indices_in_order).
    """
    if not speech_regions:
        return [], [c.index for c in cues]

    retimed: list[SrtCue] = []
    dropped: list[int] = []

    # Pre-compute speech-region starts and ends for clipping lookups.
    speech_starts = [s for s, _ in speech_regions]
    speech_ends = [e for _, e in speech_regions]

    for c in cues:
        new_start = _shift_to_new_timeline(c.start_s, speech_regions)
        new_end = _shift_to_new_timeline(c.end_s, speech_regions)

        if new_start is None and new_end is None:
            # Both endpoints in silence. If the cue wraps an entire speech region
            # (start before that region, end after), it should NOT be dropped —
            # the wrapped speech is the cue's actual content. Fall through to the
            # start-clip and end-clip branches below, which will pull both
            # endpoints to the wrapped region's boundaries.
            spans_speech = any(
                c.start_s <= s and c.end_s >= e for s, e in speech_regions
            )
            if not spans_speech:
                dropped.append(c.index)
                continue

        # Clip start: if in silence, push to start of the next speech region.
        if new_start is None:
            next_start = next((s for s in speech_starts if s >= c.start_s), None)
            if next_start is None or next_start >= c.end_s:
                dropped.append(c.index)
                continue
            new_start = _shift_to_new_timeline(next_start, speech_regions)

        # Clip end: if in silence, pull back to end of the previous speech region.
        if new_end is None:
            prev_end = next(
                (e for e in reversed(speech_ends) if e <= c.end_s), None
            )
            if prev_end is None or prev_end <= c.start_s:
                dropped.append(c.index)
                continue
            new_end = _shift_to_new_timeline(prev_end, speech_regions)

        if new_end <= new_start:
            dropped.append(c.index)
            continue

        retimed.append(SrtCue(
            index=c.index, start_s=new_start, end_s=new_end, text=c.text,
        ))

    return retimed, dropped
