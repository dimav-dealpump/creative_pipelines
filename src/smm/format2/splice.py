"""ffmpeg splice pass for format-2: insert a HeyGen name clip into the
recorded speaker template inside the budget window [3.62, 7.08).

Public surface:
    splice_name_clip(template, name_clip, output_path, *, run_dir) -> Path
    SpliceBudget                                   # named tuple of (start, end, max_clip_dur)
    Format2SpliceError                             # raised on probe / ffmpeg / budget failures

The output is a single mp4 with the original template's audio + video
for [0, 3.62) and [7.08, end], the HeyGen clip inserted at t=3.62, and
a trailing freeze-frame + silence pad filling whatever gap remains
up to t=7.08. Cues 3-7 stay at their original SRT timestamps.

WS5 (orchestrator) calls this during stage D and feeds the result into
the compositor as the single source of truth for speaker video + audio.
"""
from __future__ import annotations

import logging
import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

_log = logging.getLogger(__name__)


class Format2SpliceError(RuntimeError):
    """Raised on probe failure, budget overflow, or ffmpeg subprocess failure.

    Workstream 5 will wrap this in `Format2Error("splice", run_dir, cause)`
    at the orchestrator boundary so retry hints surface to the CLI.
    """


@dataclass(frozen=True)
class SpliceBudget:
    """Splice window arithmetic. Spec §"Splice rule (stage D)".

    `start` and `end` are the budget window boundaries in the template's
    original timeline (seconds). `max_clip_dur = end - start` is the
    maximum allowed duration of the HeyGen name clip; longer clips raise
    Format2SpliceError because there is no silent-truncation fallback.
    """

    start: float
    end: float
    max_clip_dur: float

    @classmethod
    def default(cls) -> "SpliceBudget":
        """Spec defaults: cue 2 + 0.72s inter-cue pause = [3.62, 7.08), max 3.46s."""
        return cls(start=3.62, end=7.08, max_clip_dur=3.46)


def _probe_clip_duration(path: Path) -> float:
    """Return clip duration in seconds via `ffprobe -show_entries format=duration`.

    Mirrors silence_trim.py's _probe_duration_s. Raises Format2SpliceError
    on any failure (subprocess error, missing file, malformed output).
    """
    p = Path(path)
    try:
        out = subprocess.run(
            [
                "ffprobe", "-v", "error",
                "-show_entries", "format=duration",
                "-of", "default=noprint_wrappers=1:nokey=1",
                str(p),
            ],
            capture_output=True, text=True, check=True, timeout=30,
        )
    except (subprocess.SubprocessError, OSError) as e:
        raise Format2SpliceError(f"ffprobe failed for {p}: {e}") from e
    raw = out.stdout.strip()
    try:
        return float(raw)
    except ValueError as e:
        raise Format2SpliceError(
            f"ffprobe gave non-float duration for {p}: {raw!r}"
        ) from e


def splice_name_clip(
    template: Path,
    name_clip: Path,
    output_path: Path,
    *,
    run_dir: Optional[Path] = None,
    budget: Optional[SpliceBudget] = None,
) -> Path:
    """Splice `name_clip` into `template` over the budget window.

    Args:
        template: the recorded speaker MP4 (typically REEL2_TEMPLATE).
        name_clip: the HeyGen-regenerated short clip (~2.7s expected).
        output_path: where the spliced MP4 lands. Caller owns lifecycle.
        run_dir: optional directory for ffmpeg log capture; defaults to
            output_path.parent if None.
        budget: SpliceBudget overriding the spec defaults (test injection).

    Returns:
        Absolute path to the spliced MP4 (same as `output_path`, resolved).

    Raises:
        Format2SpliceError: on ffprobe failure, ffmpeg failure, or if
            `name_clip` is longer than `budget.max_clip_dur` seconds.
    """
    raise NotImplementedError("filled in by Task 3 + Task 4")
