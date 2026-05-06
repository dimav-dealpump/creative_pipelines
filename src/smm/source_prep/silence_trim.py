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
    *,
    audio_speedup: float = 1.0,
) -> tuple[list[SrtCue], list[int]]:
    """Re-time cues onto the trimmed timeline; drop cues fully inside silence.

    Cues partially overlapping silence are clipped: start advances to the next
    speech region's start, end retreats to the previous speech region's end.
    Surviving cues keep their original 1-based indices (the extractor's
    cue_range contract depends on stable indexing).

    audio_speedup: when > 1.0, every surviving cue's start/end divides by
    this value (FB2). Stacks with the silence-trim shift: silence cut
    first, then audio compressed.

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

        if audio_speedup != 1.0:
            new_start = new_start / audio_speedup
            new_end = new_end / audio_speedup

        retimed.append(SrtCue(
            index=c.index, start_s=new_start, end_s=new_end, text=c.text,
        ))

    return retimed, dropped


def _probe_duration_s(path: Path) -> float:
    """Return duration in seconds via ffprobe. Raises TrimError on failure."""
    try:
        out = subprocess.run(
            [
                "ffprobe", "-v", "error",
                "-show_entries", "format=duration",
                "-of", "default=noprint_wrappers=1:nokey=1",
                str(path),
            ],
            capture_output=True, text=True, check=True, timeout=30,
        )
    except (subprocess.SubprocessError, OSError) as e:
        raise TrimError(f"ffprobe failed for {path}: {e}") from e
    try:
        return float(out.stdout.strip())
    except ValueError as e:
        raise TrimError(
            f"ffprobe gave non-float duration for {path}: {out.stdout!r}"
        ) from e


def _probe_has_audio(path: Path) -> bool:
    """True iff ffprobe reports at least one audio stream."""
    try:
        out = subprocess.run(
            [
                "ffprobe", "-v", "error",
                "-select_streams", "a",
                "-show_entries", "stream=codec_type",
                "-of", "csv=p=0",
                str(path),
            ],
            capture_output=True, text=True, check=True, timeout=30,
        )
    except (subprocess.SubprocessError, OSError) as e:
        raise TrimError(f"ffprobe (audio probe) failed for {path}: {e}") from e
    return bool(out.stdout.strip())


def _run_silencedetect(
    src: Path, *,
    threshold_db: float, min_silence_s: float, total_duration_s: float,
) -> list[tuple[float, float]]:
    """Run ffmpeg silencedetect; return parsed silence regions.

    timeout=60 (silencedetect on a 30s mp4 takes <1s in practice; 60s
    leaves headroom for slow disks / cold filesystem caches).
    """
    af = f"silencedetect=n={threshold_db}dB:d={min_silence_s}"
    try:
        out = subprocess.run(
            ["ffmpeg", "-nostdin", "-hide_banner", "-i", str(src),
             "-af", af, "-f", "null", "-"],
            capture_output=True, text=True, check=True, timeout=60,
        )
    except (subprocess.SubprocessError, OSError) as e:
        raise TrimError(f"ffmpeg silencedetect failed for {src}: {e}") from e
    return parse_silencedetect_stderr(out.stderr, total_duration_s=total_duration_s)


def _build_filter_complex(
    speech_regions: list[tuple[float, float]],
    *,
    audio_speedup: float = 1.0,
) -> str:
    """Build the select+aselect+concat filter_complex string.

    audio_speedup > 1.0 appends `atempo={speedup}` to the audio chain so
    the trimmed audio runs faster; the video chain is unaffected.
    Assumes input 0 has at least one video stream and at least one audio
    stream (the [0:v] / [0:a] selectors). HeyGen v3 output guarantees both.
    """
    expr = "+".join(f"between(t,{s},{e})" for s, e in speech_regions)
    audio_chain = f"[0:a]aselect='{expr}',asetpts=N/SR/TB"
    if audio_speedup != 1.0:
        audio_chain += f",atempo={audio_speedup}"
    return (
        f"[0:v]select='{expr}',setpts=N/FRAME_RATE/TB[v];"
        f"{audio_chain}[a]"
    )


def _run_trim_concat(
    *, src: Path, speech_regions: list[tuple[float, float]], out: Path,
    audio_speedup: float = 1.0,
) -> None:
    """Run ffmpeg select+aselect+concat → re-encoded mp4 at `out`.

    Atomic via .tmp + os.replace. Raises TrimError if speech_regions is
    empty (caller's job to handle the no-speech edge case) or ffmpeg fails.
    """
    if not speech_regions:
        raise TrimError("_run_trim_concat: speech_regions must be non-empty")
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_suffix(out.suffix + ".tmp")
    fc = _build_filter_complex(speech_regions, audio_speedup=audio_speedup)
    try:
        subprocess.run(
            ["ffmpeg", "-y", "-nostdin", "-hide_banner",
             "-i", str(src),
             "-filter_complex", fc,
             "-map", "[v]", "-map", "[a]",
             "-c:v", "libx264", "-c:a", "aac",
             # `-f mp4` is required because we write to <out>.mp4.tmp first
             # (atomic rename); ffmpeg can't infer the muxer from `.tmp`.
             "-f", "mp4",
             str(tmp)],
            capture_output=True, text=True, check=True, timeout=600,
        )
    except (subprocess.SubprocessError, OSError) as e:
        if tmp.exists():
            try:
                tmp.unlink()
            except OSError:
                pass
        raise TrimError(f"ffmpeg trim+concat failed for {src}: {e}") from e
    tmp.replace(out)


def trim_silence(
    src_video: Path,
    src_srt: Path,
    out_video: Path,
    out_srt: Path,
    *,
    threshold_db: float = -30.0,
    min_silence_s: float = 0.4,
    max_remove_ratio: float = 0.5,
    audio_speedup: float = 1.0,
) -> TrimResult:
    """Cut silence from src_video and re-time src_srt onto the trimmed timeline.

    Defaults match sub-spec 03: -30dB threshold, 0.4s minimum silence,
    50% maximum removal ratio (above which we raise rather than guess
    the threshold was wrong).

    audio_speedup: post-trim atempo multiplier; must be in [1.0, 2.0]. 1.0 =
    no change. ffmpeg's atempo accepts 0.5-2.0 per pass; we restrict to
    [1.0, 2.0] because FB2 only needs speedups (slowdown is out of scope)
    and we don't chain atempo for >2x. Compresses SRT cue timestamps by
    1/audio_speedup so the retimed SRT still aligns with the trimmed audio.

    Raises:
        TrimError: missing inputs, no audio stream, ffmpeg/ffprobe failure,
                   removal ratio exceeds max_remove_ratio, malformed SRT,
                   audio_speedup out of [1.0, 2.0] range.
    """
    if not (1.0 <= audio_speedup <= 2.0):
        raise TrimError(
            f"audio_speedup must be in [1.0, 2.0]; got {audio_speedup}. "
            f"Slowdown (<1.0) is out of FB2 scope; >2.0 needs atempo chaining."
        )

    src_video = Path(src_video)
    src_srt = Path(src_srt)
    out_video = Path(out_video)
    out_srt = Path(out_srt)

    if not src_video.is_file():
        raise TrimError(f"src_video does not exist: {src_video}")
    if not src_srt.is_file():
        raise TrimError(f"src_srt does not exist: {src_srt}")
    if not _probe_has_audio(src_video):
        raise TrimError(f"src_video has no audio stream: {src_video}")

    duration_s = _probe_duration_s(src_video)
    silence_regions = _run_silencedetect(
        src_video,
        threshold_db=threshold_db,
        min_silence_s=min_silence_s,
        total_duration_s=duration_s,
    )

    if not silence_regions:
        # No-op fast path: copy inputs to outputs.
        out_video.parent.mkdir(parents=True, exist_ok=True)
        out_srt.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(src_video, out_video)
        shutil.copyfile(src_srt, out_srt)
        return TrimResult(
            out_video=out_video, out_srt=out_srt,
            removed_total_s=0.0,
            speech_regions=[(0.0, duration_s)],
            new_duration_s=duration_s,
            dropped_cue_indices=[],
        )

    speech_regions = invert_to_speech_regions(silence_regions, duration_s)
    removed_total_s = sum(end - start for start, end in silence_regions)
    # `>` not `>=`: spec wording is "removes >50% of duration", so exactly 50% passes.
    if removed_total_s / duration_s > max_remove_ratio:
        raise TrimError(
            f"silencedetect would remove {removed_total_s:.2f}s of {duration_s:.2f}s "
            f"({removed_total_s / duration_s:.1%}) which exceeds max_remove_ratio "
            f"{max_remove_ratio:.1%}; the threshold ({threshold_db} dB) is likely wrong"
        )

    _run_trim_concat(src=src_video, speech_regions=speech_regions, out=out_video,
                     audio_speedup=audio_speedup)
    new_duration_s = _probe_duration_s(out_video)

    cues = parse_srt(src_srt)
    retimed, dropped = retime_cues(cues, speech_regions, audio_speedup=audio_speedup)
    if not retimed:
        raise TrimError(
            f"all SRT cues fell into silence regions or were clipped to zero duration; "
            f"original cue count {len(cues)}, dropped {dropped}"
        )
    write_srt(retimed, out_srt)

    return TrimResult(
        out_video=out_video, out_srt=out_srt,
        removed_total_s=removed_total_s,
        speech_regions=speech_regions,
        new_duration_s=new_duration_s,
        dropped_cue_indices=dropped,
    )
