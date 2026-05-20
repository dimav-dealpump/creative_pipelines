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

from smm.format2.overlays import FORMAT2_LABEL_FONT_PATH
from smm.paths import ENDCARD_CLOTHES_CLIP, ENDCARD_QUIZ_CLIP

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

# Speaker pip crop (x, y, w, h) — full recorded frame 2026-05-19 (user
# ask, follow-up to the reference-alignment pass): show the COMPLETE
# recorded speaker figure in the pip, not a head+torso window. The speaker
# template films head→lap (no legs are recorded — thighs sit at the very
# bottom edge of the 1920 source), so the full frame *is* the full figure.
#
# CRITICAL: the crop window must ENCLOSE the matted silhouette boundary
# (transparent margin around the figure). alphaextract→alphamerge yields a
# clean full-frame cut-out (speaker opaque, room transparent); a crop that
# sits *interior* to the figure discards every transparent pixel and the
# pip renders as an opaque RECTANGLE of video — not a cut-out. (The earlier
# (378,100,324,576) box was forehead/eyes only and produced exactly that
# bug; see test_reveal_pip_is_full_recorded_figure.)
#
# (0,0,1080,1920) is the whole frame: exactly 9:16 (1080·16 == 1920·9),
# even-dimensioned, trivially encloses the silhouette. Downstream scale to
# 270×480 / 324×576 (both 9:16) is undistorted. Emitted as crop=w:h:x:y.
SPEAKER_PIP_CROP: tuple[int, int, int, int] = (0, 0, 1080, 1920)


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
        # User ask 2026-05-20: pip +30% bigger AND lower so the figure's
        # bottom sits on screen-centre. pip 432x768 (9:16, +33% from 324x576),
        # horizontally centred (pip_x=(1080-432)/2=324), pip_y=192 so
        # pip_y+h=960 = screen-centre. The red banner is now a SEPARATE
        # layer drawn ON TOP of the pip (see _build_filter_complex).
        pip_x=324, pip_y=192, pip_scale_w=432, pip_scale_h=768,
    ),
    PhaseSpec(
        name="reveal_summer",
        overlay_input_idx=3,
        visible_start=3.42, visible_end=7.08,
        enable_start=3.42, enable_end=7.28,
        fade_in_st=3.42, fade_out_st=7.08,
        # User ask 2026-05-20: bigger pip + bottom flush to screen bottom.
        # 396x704 (9:16, +47% from 270x480), pip_y=1216 so pip_y+h=1920
        # (lap touches bottom edge), 40-px right inset preserved.
        pip_x=644, pip_y=1216, pip_scale_w=396, pip_scale_h=704,
    ),
    PhaseSpec(
        name="reveal_spring",
        overlay_input_idx=4,
        visible_start=7.08, visible_end=8.74,
        enable_start=6.88, enable_end=8.94,
        fade_in_st=6.88, fade_out_st=8.74,
        pip_x=644, pip_y=1216, pip_scale_w=396, pip_scale_h=704,
    ),
    PhaseSpec(
        name="reveal_autumn",
        overlay_input_idx=5,
        visible_start=8.74, visible_end=10.60,
        enable_start=8.54, enable_end=10.80,
        fade_in_st=8.54, fade_out_st=10.60,
        pip_x=644, pip_y=1216, pip_scale_w=396, pip_scale_h=704,
    ),
    PhaseSpec(
        name="reveal_winter",
        overlay_input_idx=6,
        # Held +0.6s (user ask 2026-05-18): the winter→fullscreen cut felt
        # rushed vs the "...and here's winter" audio tail.
        visible_start=10.60, visible_end=12.16,
        enable_start=10.40, enable_end=12.36,
        fade_in_st=10.40, fade_out_st=12.16,
        pip_x=644, pip_y=1216, pip_scale_w=396, pip_scale_h=704,
    ),
    # CTA outro (user ask 2026-05-20): reuse format-1's 2-phase end-card.
    # The old `fullscreen` phase (12.16 → 23.42, plain speaker) is replaced
    # by clothes Phase A (1.0 s) + quiz Phase B (3.701 s), matching the
    # timings + scales + corner-margin used by src/smm/compositor/ffmpeg_graph.py
    # for format-1's outro. The speaker still appears under both phases:
    # bottom-right PiP during clothes, full-canvas during quiz.
    PhaseSpec(
        name="clothes",
        overlay_input_idx=8,  # endcard_clothes.mp4 — see compose_reel argv
        # Crossfade margin (0.20 s) is allocated on the IN side so the
        # winter-portrait fade-out and the clothes-flatlay fade-in overlap.
        visible_start=12.16, visible_end=13.16,
        enable_start=11.96, enable_end=13.16,
        fade_in_st=11.96, fade_out_st=None,
        # Speaker PiP at bottom-right, 25% canvas width: 270×480 (9:16),
        # 32-px margin from edges → x=1080-270-32=778, y=1920-480-32=1408.
        # Same anchor + size convention as format-1 Phase A.
        pip_x=778, pip_y=1408, pip_scale_w=270, pip_scale_h=480,
    ),
    PhaseSpec(
        name="quiz",
        overlay_input_idx=9,  # endcard_quiz_cropped.mp4 — see compose_reel argv
        # Phase B is 3.701 s (matches format-1's PHASE_B_DURATION_S cap).
        # The quiz card is a top-left overlay; the speaker [0:v] is the
        # background (no separate PiP — the speaker IS the full canvas).
        visible_start=13.16, visible_end=16.86,
        enable_start=13.16, enable_end=16.86,
        fade_in_st=None, fade_out_st=None,
        pip_x=None, pip_y=None, pip_scale_w=None, pip_scale_h=None,
    ),
]

# CTA tunables — mirrors format-1's OutroTemplateConfig defaults
# (src/smm/brief.py:109-129). Same assets, same scales, same margin so the
# outro reads as the same visual brand.
_PHASE_A_PIP_PCT: float = 0.25         # speaker PiP scale during clothes phase
_PHASE_B_QUIZ_PCT: float = 0.22        # quiz card scale during quiz phase
_CORNER_MARGIN_PX: int = 32            # margin for quiz card AND speaker PiP

# The reel runs to the full spliced length (template tail = 23.42 s pre-
# speedup → ~19.1 s post). This is REQUIRED so caption cues 6-7 — the
# actual "build your style…just take the quiz in my bio" CTA copy — land
# inside the reel. The quiz card itself disappears after Phase B
# (visible_end=16.86); the matted speaker keeps delivering the CTA over a
# clean black canvas until cue 7 ends at 23.42.


CROSSFADE_S: float = 0.20
OUTPUT_FPS: int = 25
# Global playback speed-up applied to the fully composited reel (user ask
# 2026-05-18). Video is retimed with setpts=PTS/SPEED and audio with
# atempo=SPEED (atempo preserves pitch and is exact for factors ≤ 2.0), so
# A/V stay in sync and every phase/caption window scales uniformly. The
# output `-t` is the input duration / SPEED.
SPEED: float = 1.25

# Burned-caption layout. Cues 4-7 are full sentences; at 64px on a 1080px
# canvas an unwrapped line runs ~2x off-screen, so each cue is word-wrapped
# to <= _CAPTION_MAX_LINE_CHARS. The reference reel (reel_format_2.mp4)
# centers the wrapped block horizontally and vertically on the lower-middle
# of the frame — pixel-measured center y≈1356 — NOT pinned to the bottom.
# _CAPTION_LINE_STEP is the per-line vertical pitch (font + leading).
_CAPTION_FONT_SIZE: int = 64
_CAPTION_MAX_LINE_CHARS: int = 18
_CAPTION_CENTER_Y: int = 1356
_CAPTION_LINE_STEP: int = 72


def _wrap_caption_lines(
    text: str, max_chars: int = _CAPTION_MAX_LINE_CHARS
) -> list[str]:
    """Greedily word-wrap `text` so no line exceeds `max_chars`.

    Operates on the already-drawtext-escaped string (caller passes
    `cue.text`); splitting on spaces is safe because the escape helper never
    touches the space character. A single word longer than `max_chars` is
    kept on its own line rather than truncated. Always returns >= 1 line.
    """
    words = [w for w in text.split(" ") if w != ""]
    if not words:
        return [""]
    lines: list[str] = []
    cur = ""
    for w in words:
        if not cur:
            cur = w
        elif len(cur) + 1 + len(w) <= max_chars:
            cur = f"{cur} {w}"
        else:
            lines.append(cur)
            cur = w
    if cur:
        lines.append(cur)
    return lines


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
    # Banner is a separate layer (drawn ON TOP of the speaker pip) — user
    # ask 2026-05-20: "text card should be a higher layer than speaking head."
    banner_png = overlays_p / "collage_banner.png"
    if not banner_png.is_file():
        raise Format2ComposeError(
            f"collage_banner.png missing in {overlays_p}"
        )
    reveal_paths: list[Path] = []
    for season in ("summer", "spring", "autumn", "winter"):
        rp = overlays_p / f"reveal_{season}.png"
        if not rp.is_file():
            raise Format2ComposeError(f"reveal_{season}.png missing in {overlays_p}")
        reveal_paths.append(rp)

    # CTA video clips (format-1 endcard pair). Hardcoded to the shared assets
    # so the format-2 reel matches the format-1 outro visually. If we ever
    # need per-celebrity quiz cards, thread these through brief.compositor.
    clothes_clip = Path(ENDCARD_CLOTHES_CLIP)
    quiz_clip = Path(ENDCARD_QUIZ_CLIP)
    if not clothes_clip.is_file():
        raise Format2ComposeError(f"endcard clothes clip missing: {clothes_clip}")
    if not quiz_clip.is_file():
        raise Format2ComposeError(f"endcard quiz clip missing: {quiz_clip}")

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
        # Image overlays are looped: a plain `-i image.png` is a single
        # frame frozen at PTS 0, which makes the reveal `fade=t=in:alpha=1`
        # stay fully transparent for the whole reel (black body). `-loop 1`
        # emits a continuous frame stream so the time-based fades progress;
        # the output `-t duration_s` bounds the looped inputs.
        "-loop", "1", "-i", str(collage_png),
        *sum((["-loop", "1", "-i", str(r)] for r in reveal_paths), []),
        # Idx 7: banner layer drawn on top of the speaker pip in the collage
        # phase (user ask 2026-05-20). Must be last so reveal idx 3..6 stay
        # contiguous and PHASE_TIMINGS.overlay_input_idx maps 1-to-1.
        "-loop", "1", "-i", str(banner_png),
        # Idx 8 + 9: CTA endcard clips (user ask 2026-05-20). Same pattern as
        # src/smm/compositor/ffmpeg_graph.py: -itsoffset shifts the clip's
        # PTS to the phase start, -t bounds decode to the phase duration.
        # NO `-loop 1` — these are video, not still images. If the clothes
        # clip (1.5 s) or quiz clip (2.13 s) is shorter than its phase, the
        # overlay holds on the last frame for the remainder (matches format-1).
        "-itsoffset", "12.160",
        "-t", "1.000",
        "-i", str(clothes_clip),
        "-itsoffset", "13.160",
        "-t", "3.701",
        "-i", str(quiz_clip),
        "-filter_complex", fc,
        "-map", "[v_final]", "-map", "[out_a]",
        "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "18", "-preset", "medium",
        "-c:a", "aac", "-b:a", "192k",
        "-r", str(OUTPUT_FPS),
        # Reel runs the full spliced length so caption cues 6-7 (the actual
        # build-your-style / take-the-quiz CTA copy) land inside the output.
        # SPEED retimes everything by 1.25× uniformly.
        "-t", f"{duration_s / SPEED}",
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

        # speaker pip (matte alpha → background-free cut-out)
        [1:v]alphaextract -> [matte_a]
        [0:v][matte_a]alphamerge -> [spk_rgba]
        [spk_rgba]crop=w:h:x:y -> [spk_crop]
        [spk_crop]split=5 -> [sc_collage][sc_summer][sc_spring][sc_autumn][sc_winter]
        [sc_collage]scale=<collage pip> -> [pip_collage]
        [sc_<season>]scale=<figure>,pad=<+footroom> -> [pip_<season>]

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

        # captions (Task 4)  -> [v_comp]

        # global speed-up (SPEED=1.25)
        [v_comp]setpts=PTS/1.25 -> [v_final]
        [0:a]atempo=1.25 -> [out_a]
    """
    x, y, w, h = SPEAKER_PIP_CROP

    parts: list[str] = [
        # Speaker pip preparation. The matte is a ProRes 4444 clip whose
        # ALPHA channel is the RVM speaker silhouette; its RGB is the speaker
        # over a decorative background. alphaextract pulls that true alpha
        # mask, which we then apply to the clean spliced speaker so the pip
        # is a background-free cut-out. (alphamerge on the raw matte would
        # use its luma instead → an opaque rectangle of the speaker's room.)
        "[1:v]alphaextract[matte_a]",
        "[0:v][matte_a]alphamerge[spk_rgba]",
        # ffmpeg crop syntax is crop=w:h:x:y (SPEAKER_PIP_CROP is x,y,w,h).
        f"[spk_rgba]crop={w}:{h}:{x}:{y}[spk_crop]",
        # Black base canvas (use mp4 duration via -t at output time).
        f"color=c=black:s=1080x1920:r={OUTPUT_FPS}[base]",
    ]

    # An ffmpeg filtergraph link connects one filter output to exactly one
    # input. The cropped speaker feeds the collage pip, each reveal pip AND
    # the clothes-phase PiP, so it must be `split` into a dedicated stream
    # for each consumer — otherwise downstream overlays render a dangling
    # input (ffmpeg's "label not connected" error).
    reveal_shorts = [
        p.name.removeprefix("reveal_")
        for p in PHASE_TIMINGS
        if p.name.startswith("reveal_")
    ]
    # Pip display sizes come from PHASE_TIMINGS so the geometry has a single
    # source of truth (mirrored by overlays.PIP_HOLE_* for documentation).
    _collage_spec = next(p for p in PHASE_TIMINGS if p.name == "collage")
    _reveal_spec = next(p for p in PHASE_TIMINGS if p.name.startswith("reveal_"))
    _clothes_spec = next(p for p in PHASE_TIMINGS if p.name == "clothes")
    _cw, _ch = _collage_spec.pip_scale_w, _collage_spec.pip_scale_h
    _rw, _rh = _reveal_spec.pip_scale_w, _reveal_spec.pip_scale_h
    _kw, _kh = _clothes_spec.pip_scale_w, _clothes_spec.pip_scale_h
    # Reference layout (reel_format_2.mp4): the head+torso crop (324×576,
    # 9:16) is scaled undistorted to the reveal pip size (270×480, also
    # 9:16) and placed bottom-right — no transparent footroom pad.
    _reveal_pip = f"scale={_rw}:{_rh}"
    # Consumers: collage + 4 reveal pips + clothes-phase PiP + 1 full-canvas
    # CTA-tail speaker (matted, background-free — user ask 2026-05-20).
    n_pip = 1 + len(reveal_shorts) + 1 + 1
    split_labels = (
        ["sc_collage"]
        + [f"sc_{s}" for s in reveal_shorts]
        + ["sc_clothes", "sc_full"]
    )
    parts.append(
        f"[spk_crop]split={n_pip}"
        + "".join(f"[{lbl}]" for lbl in split_labels)
    )
    parts.append(f"[sc_collage]scale={_cw}:{_ch}[pip_collage]")
    for s in reveal_shorts:
        parts.append(f"[sc_{s}]{_reveal_pip}[pip_{s}]")
    parts.append(f"[sc_clothes]scale={_kw}:{_kh}[pip_clothes]")

    # Track the latest video label so each phase chains onto the previous one.
    prev_v = "base"

    for phase in PHASE_TIMINGS:
        if phase.name == "collage":
            # Layer order (bottom→top, user ask 2026-05-20):
            #   base → 2x2 grid (idx 2) → speaker pip → banner (idx 7)
            # The banner is the top layer so the red pill sits ON TOP of the
            # pip's lower edge when the pip overhangs the banner's vertical
            # band. Banner shares the collage's fade-out window.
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
                f"[bg1_pip]"
            )
            # Banner = ffmpeg input idx 7 (last image input — see compose_reel
            # argv). Same fade-out as the grid so the whole collage card
            # crossfades out together.
            parts.append(
                f"[7:v]format=yuva420p,"
                f"fade=t=out:st={phase.fade_out_st}:d={CROSSFADE_S}:alpha=1"
                f"[banner_a]"
            )
            parts.append(
                f"[bg1_pip][banner_a]"
                f"overlay=enable='between(t,{phase.enable_start},{phase.enable_end})'"
                f"[v1]"
            )
            prev_v = "v1"
        elif phase.name == "clothes":
            # CTA Phase A: clothes flatlay covers the canvas + speaker PiP
            # at bottom-right. We also emit the matted-speaker fade-in here
            # because the speaker is the background for clothes, quiz AND
            # the cues 6-7 caption tail (out to 23.42); once faded in at
            # 11.96 it stays on screen for the rest of the reel.
            #
            # Source is [sc_full] (matted cut-out, NOT raw [0:v]) so the
            # studio/room background is gone — only the speaker silhouette
            # shows. fade=alpha=1 modulates the alpha channel so the cut-out
            # shape is preserved during the 200 ms cross-in from winter.
            # The transparent regions show the black [base] canvas behind.
            parts.append(
                f"[sc_full]format=yuva420p,"
                f"fade=t=in:st={phase.fade_in_st}:d={CROSSFADE_S}:alpha=1"
                f"[full]"
            )
            parts.append(
                f"[{prev_v}][full]"
                f"overlay=enable='gte(t,{phase.fade_in_st})'"
                f"[v_full]"
            )
            # Clothes flatlay, full canvas, 1.0 s window. Matches format-1's
            # outro_clothes overlay (compositor/ffmpeg_graph.py:482-494).
            parts.append(
                f"[{phase.overlay_input_idx}:v]format=yuva420p[clothes_v]"
            )
            parts.append(
                f"[v_full][clothes_v]"
                f"overlay=x=0:y=0:"
                f"enable='between(t,{phase.visible_start},{phase.visible_end})'"
                f":format=auto"
                f"[v_clothes]"
            )
            # Speaker PiP at bottom-right, only during Phase A.
            parts.append(
                f"[v_clothes][pip_clothes]"
                f"overlay=x={phase.pip_x}:y={phase.pip_y}:"
                f"enable='between(t,{phase.visible_start},{phase.visible_end})'"
                f"[v_clothes_pip]"
            )
            prev_v = "v_clothes_pip"
        elif phase.name == "quiz":
            # CTA Phase B: quiz card overlay at top-left, 22% canvas width.
            # No chroma key — green background is part of the visual (matches
            # format-1's user-confirmed 2026-05-11 demo decision; see
            # compositor/ffmpeg_graph.py:507-508).
            parts.append(
                f"[{phase.overlay_input_idx}:v]"
                f"scale=iw*{_PHASE_B_QUIZ_PCT}:-2[quiz_scaled]"
            )
            parts.append(
                f"[{prev_v}][quiz_scaled]"
                f"overlay=x={_CORNER_MARGIN_PX}:y={_CORNER_MARGIN_PX}:"
                f"enable='between(t,{phase.visible_start},{phase.visible_end})'"
                f":format=auto"
                f"[v_quiz]"
            )
            prev_v = "v_quiz"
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
                f"[v_{short}_pre][pip_{short}]"
                f"overlay=x={phase.pip_x}:y={phase.pip_y}:"
                f"enable='between(t,{phase.enable_start},{phase.enable_end})'"
                f"[v_{short}_pip]"
            )
            prev_v = f"v_{short}_pip"

    # Captions (Task 4). With captions=[], we just rename the current
    # terminal label to [v_final] so the output mapping is stable.
    if captions:
        # Flatten every cue into its wrapped lines, then emit one centered
        # drawtext per line. Reference layout: the wrapped block is centered
        # on _CAPTION_CENTER_Y (lower-middle). For a cue of n lines, line li
        # is offset by (li - (n-1)/2)·_CAPTION_LINE_STEP from that centre;
        # the -text_h/2 keeps each glyph row vertically centred in its slot.
        draw_ops: list[tuple[CaptionCue, str, int]] = []
        for cue in captions:
            wrapped = _wrap_caption_lines(cue.text)
            n = len(wrapped)
            for li, line in enumerate(wrapped):
                off = li * _CAPTION_LINE_STEP - (n - 1) * _CAPTION_LINE_STEP // 2
                draw_ops.append((cue, line, off))
        for k, (cue, line, off) in enumerate(draw_ops):
            next_v = "v_comp" if k == len(draw_ops) - 1 else f"cap{k}"
            if off > 0:
                y_expr = f"{_CAPTION_CENTER_Y}+{off}-text_h/2"
            elif off < 0:
                y_expr = f"{_CAPTION_CENTER_Y}-{-off}-text_h/2"
            else:
                y_expr = f"{_CAPTION_CENTER_Y}-text_h/2"
            parts.append(
                f"[{prev_v}]drawtext=text='{line}':"
                f"enable='between(t,{cue.enable_start},{cue.enable_end})':"
                # Shared font + shared style with the reveal season labels
                # (user ask 2026-05-20: "same font" + "keep style also same").
                # Style: white fill + soft 2-px black drop shadow at α≈0.78,
                # NO outline — matches render_reveal's draw.text pair.
                f"fontfile='{FORMAT2_LABEL_FONT_PATH}':"
                f"fontcolor=white:"
                f"shadowcolor=black@0.78:shadowx=2:shadowy=2:"
                f"fontsize={_CAPTION_FONT_SIZE}:"
                f"x=(w-text_w)/2:y={y_expr}"
                f"[{next_v}]"
            )
            prev_v = next_v
    else:
        # Just relabel the terminal video so the speed stage has a stable
        # input label.
        parts.append(f"[{prev_v}]null[v_comp]")

    # Global speed-up: retime the fully composited video + audio by SPEED so
    # every phase, fade and caption window scales uniformly and stays in
    # A/V sync. setpts drops PTS; atempo preserves pitch.
    parts.append(f"[v_comp]setpts=PTS/{SPEED}[v_final]")
    parts.append(f"[0:a]atempo={SPEED}[out_a]")
    return ";".join(parts)
