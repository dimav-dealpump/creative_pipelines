"""ffmpeg splice pass for format-2: insert a HeyGen name clip into the
recorded speaker template inside the budget window [3.62, 7.08).

Public surface:
    splice_name_clip(template, name_clip, output_path, *, budget) -> Path
    SpliceBudget                                   # named tuple of (start, end, max_clip_dur)
    Format2SpliceError                             # raised on probe / ffmpeg / budget failures
"""
from __future__ import annotations

import logging
import os
import subprocess
from dataclasses import dataclass
from pathlib import Path

_log = logging.getLogger(__name__)


class Format2SpliceError(RuntimeError):
    """Raised on probe failure, budget overflow, or ffmpeg subprocess failure."""


@dataclass(frozen=True)
class SpliceBudget:
    """Splice window arithmetic. Spec §"Splice rule (stage D)"."""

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


def _build_filter_complex(
    *,
    budget: SpliceBudget,
    name_clip_duration: float,
) -> str:
    """Build the single-pass filter_complex string.

    Layout (template = input 0, name clip = input 1):

        [0:v]trim=0:{start},setpts=PTS-STARTPTS[v_head]
        [0:a]atrim=0:{start},asetpts=PTS-STARTPTS[a_head]
        [1:v]setpts=PTS-STARTPTS,tpad=stop_mode=clone:stop_duration={pad}[v_mid]
        [1:a]asetpts=PTS-STARTPTS,apad=pad_dur={pad}[a_mid]
        [0:v]trim={end},setpts=PTS-STARTPTS[v_tail]
        [0:a]atrim={end},asetpts=PTS-STARTPTS[a_tail]
        [v_head][v_mid][v_tail]concat=n=3:v=1:a=0[v]
        [a_head][a_mid][a_tail]concat=n=3:v=0:a=1[a]

    `pad` = budget.max_clip_dur - name_clip_duration (>=0).
    """
    pad = max(0.0, budget.max_clip_dur - name_clip_duration)
    # Use stop_mode=clone so the freeze frame is the LAST frame of the name
    # clip (the host's lips closed on the name); the alternative `add` mode
    # would emit black frames during the pad and the cross-fade window
    # would expose them. apad pads silence, which is the spec's directive.
    return (
        f"[0:v]trim=0:{budget.start},setpts=PTS-STARTPTS[v_head];"
        f"[0:a]atrim=0:{budget.start},asetpts=PTS-STARTPTS[a_head];"
        f"[1:v]setpts=PTS-STARTPTS,"
        f"tpad=stop_mode=clone:stop_duration={pad}[v_mid];"
        f"[1:a]asetpts=PTS-STARTPTS,apad=pad_dur={pad}[a_mid];"
        f"[0:v]trim={budget.end},setpts=PTS-STARTPTS[v_tail];"
        f"[0:a]atrim={budget.end},asetpts=PTS-STARTPTS[a_tail];"
        f"[v_head][v_mid][v_tail]concat=n=3:v=1:a=0[v];"
        f"[a_head][a_mid][a_tail]concat=n=3:v=0:a=1[a]"
    )


def splice_name_clip(
    template: Path,
    name_clip: Path,
    output_path: Path,
    *,
    budget: SpliceBudget | None = None,
) -> Path:
    """Splice `name_clip` into `template` over the budget window.

    Args:
        template: the recorded speaker MP4 (typically REEL2_TEMPLATE).
        name_clip: the HeyGen-regenerated short clip (~2.7s expected).
        output_path: where the spliced MP4 lands.
        budget: SpliceBudget overriding the spec defaults (test injection).

    Returns:
        Absolute path to the spliced MP4 (same as `output_path`, resolved).

    Raises:
        Format2SpliceError: on ffprobe failure, ffmpeg failure, or if
            `name_clip` is longer than `budget.max_clip_dur` seconds.
    """
    template_p = Path(template)
    name_clip_p = Path(name_clip)
    output_p = Path(output_path)
    b = budget or SpliceBudget.default()

    if not template_p.is_file():
        raise Format2SpliceError(f"template does not exist: {template_p}")
    if not name_clip_p.is_file():
        raise Format2SpliceError(f"name_clip does not exist: {name_clip_p}")

    name_clip_dur = _probe_clip_duration(name_clip_p)
    if name_clip_dur > b.max_clip_dur + 1e-3:  # 1ms tolerance for ffprobe rounding
        raise Format2SpliceError(
            "name clip too long for splice budget; retry at higher heygen.speed"
        )

    fc = _build_filter_complex(budget=b, name_clip_duration=name_clip_dur)

    output_p.parent.mkdir(parents=True, exist_ok=True)
    tmp_out = output_p.with_suffix(output_p.suffix + ".tmp")
    argv = [
        "ffmpeg", "-y", "-nostdin", "-hide_banner", "-loglevel", "error",
        "-i", str(template_p),
        "-i", str(name_clip_p),
        "-filter_complex", fc,
        "-map", "[v]", "-map", "[a]",
        "-c:v", "libx264", "-c:a", "aac",
        # `-f mp4` is required because tmp_out has a `.mp4.tmp` suffix; ffmpeg
        # cannot infer the muxer from `.tmp`. Same fix as silence_trim.
        "-f", "mp4",
        str(tmp_out),
    ]
    _log.info(
        "splice_name_clip: template=%s name_clip=%s (%.3fs) → %s",
        template_p, name_clip_p, name_clip_dur, output_p,
    )
    try:
        subprocess.run(argv, capture_output=True, text=True, check=True, timeout=600)
    except (subprocess.SubprocessError, OSError) as e:
        if tmp_out.exists():
            try:
                tmp_out.unlink()
            except OSError:
                pass
        raise Format2SpliceError(f"ffmpeg splice failed for {template_p}: {e}") from e

    try:
        os.replace(tmp_out, output_p)
    except OSError as e:
        if tmp_out.exists():
            try:
                tmp_out.unlink()
            except OSError:
                pass
        raise Format2SpliceError(
            f"failed to rename {tmp_out} -> {output_p}: {e}"
        ) from e
    return output_p.resolve()
