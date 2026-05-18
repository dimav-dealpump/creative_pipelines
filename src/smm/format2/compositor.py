"""Format-2 compositor (workstream 5).

Single ffmpeg `filter_complex` pass that composites:

    [0]  spliced.mp4              base speaker video + audio (from WS3)
    [1]  matte.mov                ProRes 4444 alpha matte (from WS3)
    [2]  overlays/collage.png     2x2 portrait grid + name banner (WS4)
    [3-6] reveal_<season>.png     4 full-frame portrait reveals (WS4)

into a single 1080x1920 H.264/AAC reel.mp4 with 200ms crossfades between
phases and burned captions on cues 4-7. ADR-001: subprocess.run, no
ffmpeg-python.

Public surface:
    compose_reel(*, spliced, matte, overlays_dir, brief, srt_cues, out_path)
    NAME_CLIP_SCRIPT          str — template for HeyGen stage A
    SPEAKER_PIP_CROP          (x, y, w, h) — speaker bbox in spliced.mp4
    PHASE_TIMINGS             list[PhaseSpec] — 6 phases from spec timeline
    PhaseSpec                 dataclass
    Format2ComposeError       raised on argv build / ffmpeg / probe failure

Spec: docs/superpowers/specs/2026-05-14-smm-format-2-workstream-5-compositor-orchestrator-design.md
"""
from __future__ import annotations

import logging
import os
import subprocess
from dataclasses import dataclass
from pathlib import Path

_log = logging.getLogger(__name__)


class Format2ComposeError(RuntimeError):
    """Raised by compose_reel on argv build, ffmpeg, or probe failure.

    WS5's orchestrator wraps this in `Format2Error("compose", run_dir, cause)`.
    """


# ---------------------------------------------------------------------------
# Constants — derived once during WS5 plan execution (Task 1 of the plan).
# ---------------------------------------------------------------------------

NAME_CLIP_SCRIPT: str = "Here's what {name} looks like as a summer."
"""Stage-A HeyGen script template. The orchestrator substitutes
`brief.celebrity.name` and renders the resulting one-line take. Aligns
with template SRT cue 2: 'Here's what Eva Longoria looks like as a summer.'
"""

# Speaker pip crop — measured 2026-05-14 from a sample frame of the matted
# template at t=8s. Aspect ratio must be exactly 9:16 (324:576) so the
# downstream scale=324:576 / scale=270:480 filters don't distort the pip.
# To re-measure after a template re-record:
#   1. python -c "from smm.format2 import matte_template; from smm.paths import REEL2_TEMPLATE; print(matte_template(REEL2_TEMPLATE))"
#   2. ffmpeg -y -ss 8 -i <matte.mov> -vframes 1 frame.png
#   3. eyeball head+shoulders bbox; constrain w:h to 9:16; round to even pixels.
SPEAKER_PIP_CROP: tuple[int, int, int, int] = (378, 100, 324, 576)


@dataclass(frozen=True)
class PhaseSpec:
    """One phase of the reel's overlay timeline.

    visible_start/end mark when the phase's content is meant to be on-screen
    *visually*; enable_start/end include the 200ms crossfade margin and so are
    what feeds into the ffmpeg `enable=between(t,...)` expression. fade_in_st
    and fade_out_st are the ffmpeg `fade` filter start times (None = no fade
    on that side, e.g. collage has no fade-in, fullscreen has no fade-out).
    """

    name: str
    overlay_input_idx: int  # ffmpeg input index (collage=2, reveals=3..6, fullscreen=0)
    visible_start: float
    visible_end: float
    enable_start: float
    enable_end: float
    fade_in_st: float | None
    fade_out_st: float | None
    pip_x: int | None       # None = no pip in this phase (fullscreen)
    pip_y: int | None
    pip_scale_w: int | None  # 324 for collage, 270 for reveals, None for fullscreen
    pip_scale_h: int | None


# Phase table from spec §"Timeline" (2026-05-12 umbrella) and §"Phase timings"
# (2026-05-14 WS5 design). 200ms crossfades between adjacent phases.
PHASE_TIMINGS: list[PhaseSpec] = [
    PhaseSpec(
        name="collage",
        overlay_input_idx=2,
        visible_start=0.00, visible_end=3.42,
        enable_start=0.00, enable_end=3.62,
        fade_in_st=None, fade_out_st=3.42,
        pip_x=378, pip_y=672, pip_scale_w=324, pip_scale_h=576,
    ),
    PhaseSpec(
        name="reveal_summer",
        overlay_input_idx=3,
        visible_start=3.42, visible_end=7.08,
        enable_start=3.42, enable_end=7.28,
        fade_in_st=3.42, fade_out_st=7.08,
        pip_x=770, pip_y=1400, pip_scale_w=270, pip_scale_h=480,
    ),
    PhaseSpec(
        name="reveal_spring",
        overlay_input_idx=4,
        visible_start=7.08, visible_end=8.74,
        enable_start=6.88, enable_end=8.94,
        fade_in_st=6.88, fade_out_st=8.74,
        pip_x=770, pip_y=1400, pip_scale_w=270, pip_scale_h=480,
    ),
    PhaseSpec(
        name="reveal_autumn",
        overlay_input_idx=5,
        visible_start=8.74, visible_end=10.60,
        enable_start=8.54, enable_end=10.80,
        fade_in_st=8.54, fade_out_st=10.60,
        pip_x=770, pip_y=1400, pip_scale_w=270, pip_scale_h=480,
    ),
    PhaseSpec(
        name="reveal_winter",
        overlay_input_idx=6,
        visible_start=10.60, visible_end=11.56,
        enable_start=10.40, enable_end=11.76,
        fade_in_st=10.40, fade_out_st=11.56,
        pip_x=770, pip_y=1400, pip_scale_w=270, pip_scale_h=480,
    ),
    PhaseSpec(
        name="fullscreen",
        overlay_input_idx=0,
        visible_start=11.56, visible_end=23.42,
        enable_start=11.36, enable_end=23.42,
        fade_in_st=11.36, fade_out_st=None,
        pip_x=None, pip_y=None, pip_scale_w=None, pip_scale_h=None,
    ),
]


CROSSFADE_S: float = 0.20
OUTPUT_FPS: int = 25


def _probe_duration_s(path: Path) -> float:
    """Return clip duration in seconds via `ffprobe -show_entries format=duration`."""
    p = Path(path)
    try:
        out = subprocess.run(
            ["ffprobe", "-v", "error",
             "-show_entries", "format=duration",
             "-of", "default=noprint_wrappers=1:nokey=1",
             str(p)],
            capture_output=True, text=True, check=True, timeout=30,
        )
    except (subprocess.SubprocessError, OSError) as e:
        raise Format2ComposeError(f"ffprobe failed for {p}: {e}") from e
    raw = out.stdout.strip()
    try:
        return float(raw)
    except ValueError as e:
        raise Format2ComposeError(
            f"ffprobe gave non-float duration for {p}: {raw!r}"
        ) from e


def compose_reel(
    *,
    spliced: Path,
    matte: Path,
    overlays_dir: Path,
    brief,
    srt_cues: list,
    out_path: Path,
) -> Path:
    """Single ffmpeg filter_complex pass producing the final reel.

    Args:
        spliced: WS3 spliced.mp4 (template + name clip).
        matte: WS3 cached ProRes 4444 alpha matte for the template.
        overlays_dir: directory containing collage.png + reveal_<season>.png.
        brief: Format2Brief — read for compositor.burned_captions.{enabled,...}.
        srt_cues: parsed SRT cues from brief.template.srt_path. Cues 4-7 are
            burned as drawtext when `brief.compositor.burned_captions.enabled`.
        out_path: where the final reel.mp4 lands. Atomic via .tmp + os.replace.

    Returns:
        Absolute path to the produced reel (`out_path.resolve()`).

    Raises:
        Format2ComposeError on missing input, ffprobe/ffmpeg failure, or
        atomic-rename failure. tmp output is cleaned up on failure.
    """
    spliced_p = Path(spliced)
    matte_p = Path(matte)
    overlays_p = Path(overlays_dir)
    out_p = Path(out_path)

    # 1. Existence checks (fail fast, before any subprocess).
    if not spliced_p.is_file():
        raise Format2ComposeError(f"spliced does not exist: {spliced_p}")
    if not matte_p.is_file():
        raise Format2ComposeError(f"matte does not exist: {matte_p}")
    collage_png = overlays_p / "collage.png"
    if not collage_png.is_file():
        raise Format2ComposeError(f"collage.png missing in {overlays_p}")
    reveal_paths: list[Path] = []
    for season in ("summer", "spring", "autumn", "winter"):
        rp = overlays_p / f"reveal_{season}.png"
        if not rp.is_file():
            raise Format2ComposeError(f"reveal_{season}.png missing in {overlays_p}")
        reveal_paths.append(rp)

    # 2. Duration of the spliced video drives -t.
    duration_s = _probe_duration_s(spliced_p)

    # 3. Caption cues: cues 4-7 if enabled, else empty list.
    captions: list[CaptionCue] = []
    if getattr(brief.compositor.burned_captions, "enabled", True):
        for cue in srt_cues:
            if 4 <= cue.index <= 7:
                captions.append(CaptionCue(
                    text=_escape_drawtext_text(cue.text),
                    enable_start=cue.start_s,
                    enable_end=cue.end_s,
                ))

    # 4. Build filter_complex and ffmpeg argv.
    fc = _build_filter_complex(captions=captions)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    tmp_out = out_p.with_suffix(out_p.suffix + ".tmp")

    argv = [
        "ffmpeg", "-y", "-nostdin", "-hide_banner", "-loglevel", "error",
        "-i", str(spliced_p),
        "-i", str(matte_p),
        "-i", str(collage_png),
        *sum((["-i", str(r)] for r in reveal_paths), []),
        "-filter_complex", fc,
        "-map", "[v_final]", "-map", "[out_a]",
        "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "18", "-preset", "medium",
        "-c:a", "aac", "-b:a", "192k",
        "-r", str(OUTPUT_FPS),
        "-t", f"{duration_s}",
        "-f", "mp4",
        str(tmp_out),
    ]

    _log.info("compose_reel: spliced=%s -> %s (dur=%.3fs, %d captions)",
              spliced_p, out_p, duration_s, len(captions))
    try:
        subprocess.run(argv, capture_output=True, text=True, check=True, timeout=600)
    except (subprocess.SubprocessError, OSError) as e:
        if tmp_out.exists():
            try:
                tmp_out.unlink()
            except OSError:
                pass
        raise Format2ComposeError(f"ffmpeg compose failed for {out_p}: {e}") from e

    try:
        os.replace(tmp_out, out_p)
    except OSError as e:
        if tmp_out.exists():
            try:
                tmp_out.unlink()
            except OSError:
                pass
        raise Format2ComposeError(
            f"failed to rename {tmp_out} -> {out_p}: {e}"
        ) from e
    return out_p.resolve()


# ---------------------------------------------------------------------------
# drawtext escape helper
# ---------------------------------------------------------------------------

def _escape_drawtext_text(text: str) -> str:
    """Escape `text` for safe inclusion in a drawtext `text='...'` argument.

    drawtext interprets these characters specially when they appear inside
    a single-quoted text argument:

        :   filter argument separator
        '   end-of-quoted-region (closes the text= value early)
        \\   escape character
        %   prefix for %{...} expansions (e.g. %{n}, %{pts})

    We escape \\, :, and % with a leading backslash. We replace the ASCII
    apostrophe with U+2019 RIGHT SINGLE QUOTATION MARK rather than escape
    it — the typographic form reads better in burned captions and dodges
    the awkward four-char `\\'` shell quoting that drawtext requires.
    """
    # Order matters: escape backslash first so subsequent backslash inserts
    # don't get re-escaped.
    out = text.replace("\\", "\\\\")
    out = out.replace("%", "\\%")
    out = out.replace(":", "\\:")
    out = out.replace("'", "’")  # ASCII ' -> U+2019 RIGHT SINGLE QUOTATION MARK
    return out


# ---------------------------------------------------------------------------
# filter_complex builder
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class CaptionCue:
    """One drawtext entry for a burned caption."""

    text: str            # already escaped via _escape_drawtext_text
    enable_start: float  # cue start in seconds
    enable_end: float    # cue end in seconds


def _build_filter_complex(*, captions: list["CaptionCue"]) -> str:
    """Build the full filter_complex string for compose_reel.

    Caller is responsible for pre-escaping caption text via
    _escape_drawtext_text. captions=[] omits the drawtext layer.

    Graph shape (top to bottom):

        # speaker pip
        [0:v][1:v]alphamerge -> [spk_rgba]
        [spk_rgba]crop=x:y:w:h -> [spk_crop]
        [spk_crop]scale=324:576 -> [pip_collage]
        [spk_crop]scale=270:480 -> [pip_reveal]

        # base canvas
        color=c=black:s=1080x1920:r=25 -> [base]

        # collage hook
        [2:v]format=yuva420p,fade=t=out:st=3.42:d=0.2:alpha=1 -> [collage_a]
        [base][collage_a]overlay=enable='between(t,0,3.62)' -> [bg1]
        [bg1][pip_collage]overlay=x=378:y=672:enable='between(t,0,3.62)' -> [v1]

        # 4 reveal phases (each with crossfades on both sides)
        ...

        # fullscreen phase
        [0:v]fade=t=in:st=11.36:d=0.2 -> [full]
        [v_winter_pip][full]overlay=enable='gte(t,11.36)' -> [vfs]

        # captions (Task 4)

        # audio
        [0:a]anull -> [out_a]
    """
    x, y, w, h = SPEAKER_PIP_CROP

    parts: list[str] = [
        # Speaker pip preparation.
        "[0:v][1:v]alphamerge[spk_rgba]",
        f"[spk_rgba]crop={x}:{y}:{w}:{h}[spk_crop]",
        "[spk_crop]scale=324:576[pip_collage]",
        "[spk_crop]scale=270:480[pip_reveal]",
        # Black base canvas (use mp4 duration via -t at output time).
        f"color=c=black:s=1080x1920:r={OUTPUT_FPS}[base]",
    ]

    # Track the latest video label so each phase chains onto the previous one.
    prev_v = "base"

    for phase in PHASE_TIMINGS:
        if phase.name == "collage":
            parts.append(
                f"[{phase.overlay_input_idx}:v]format=yuva420p,"
                f"fade=t=out:st={phase.fade_out_st}:d={CROSSFADE_S}:alpha=1"
                f"[collage_a]"
            )
            parts.append(
                f"[{prev_v}][collage_a]"
                f"overlay=enable='between(t,{phase.enable_start},{phase.enable_end})'"
                f"[bg1]"
            )
            parts.append(
                f"[bg1][pip_collage]"
                f"overlay=x={phase.pip_x}:y={phase.pip_y}:"
                f"enable='between(t,{phase.enable_start},{phase.enable_end})'"
                f"[v1]"
            )
            prev_v = "v1"
        elif phase.name == "fullscreen":
            parts.append(
                f"[0:v]fade=t=in:st={phase.fade_in_st}:d={CROSSFADE_S}[full]"
            )
            parts.append(
                f"[{prev_v}][full]"
                f"overlay=enable='gte(t,{phase.enable_start})'"
                f"[vfs]"
            )
            prev_v = "vfs"
        else:
            # reveal_<season>
            slot = phase.name  # e.g. "reveal_summer"
            short = slot.removeprefix("reveal_")  # "summer"
            parts.append(
                f"[{phase.overlay_input_idx}:v]format=yuva420p,"
                f"fade=t=in:st={phase.fade_in_st}:d={CROSSFADE_S}:alpha=1,"
                f"fade=t=out:st={phase.fade_out_st}:d={CROSSFADE_S}:alpha=1"
                f"[r_{short}]"
            )
            parts.append(
                f"[{prev_v}][r_{short}]"
                f"overlay=enable='between(t,{phase.enable_start},{phase.enable_end})'"
                f"[v_{short}_pre]"
            )
            parts.append(
                f"[v_{short}_pre][pip_reveal]"
                f"overlay=x={phase.pip_x}:y={phase.pip_y}:"
                f"enable='between(t,{phase.enable_start},{phase.enable_end})'"
                f"[v_{short}_pip]"
            )
            prev_v = f"v_{short}_pip"

    # Captions (Task 4). With captions=[], we just rename the current
    # terminal label to [v_final] so the output mapping is stable.
    if captions:
        for i, cue in enumerate(captions):
            next_v = "v_final" if i == len(captions) - 1 else f"vc{i+4}"
            parts.append(
                f"[{prev_v}]drawtext=text='{cue.text}':"
                f"enable='between(t,{cue.enable_start},{cue.enable_end})':"
                f"fontcolor=white:bordercolor=black:borderw=4:fontsize=64:"
                f"x=(w-text_w)/2:y=h-text_h-200"
                f"[{next_v}]"
            )
            prev_v = next_v
    else:
        # Just relabel the terminal video so output mapping stays [v_final].
        parts.append(f"[{prev_v}]null[v_final]")

    # Audio passthrough.
    parts.append("[0:a]anull[out_a]")
    return ";".join(parts)
