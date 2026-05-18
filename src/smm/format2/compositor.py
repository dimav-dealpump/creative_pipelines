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

from dataclasses import dataclass
from pathlib import Path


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


def compose_reel(
    *,
    spliced: Path,
    matte: Path,
    overlays_dir: Path,
    brief,
    srt_cues: list,
    out_path: Path,
) -> Path:
    """Stub — implementation lands in subsequent tasks."""
    raise NotImplementedError("compose_reel ships in Task 5")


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
