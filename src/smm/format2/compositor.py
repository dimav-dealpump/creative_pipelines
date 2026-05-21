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
    PhaseSpec(
        name="fullscreen",
        overlay_input_idx=0,
        # Starts +0.6s later to match the extended winter hold above.
        visible_start=12.16, visible_end=23.42,
        enable_start=11.96, enable_end=23.42,
        fade_in_st=11.96, fade_out_st=None,
        pip_x=None, pip_y=None, pip_scale_w=None, pip_scale_h=None,
    ),
]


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

    # 2. Duration of the spliced video drives -t.
    duration_s = _probe_duration_s(spliced_p)

    # Per-brief speedup overrides the module-level SPEED default. Validated to
    # [1.0, 2.0] in validate_brief; getattr keeps test fixtures (or hand-built
    # configs predating the field) working by falling back to the constant.
    speed = float(getattr(brief.compositor, "speed", SPEED))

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
    fc = _build_filter_complex(captions=captions, speed=speed)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    tmp_out = out_p.with_suffix(out_p.suffix + ".tmp")

    argv = [
        "ffmpeg", "-y", "-nostdin", "-hide_banner", "-loglevel", "error",
        # `-loglevel error` does NOT silence the libx264/aac `-stats` lines
        # that ffmpeg emits to stderr while encoding. Under capture_output=True
        # those still flow into a PIPE whose ~64 KB buffer fills and deadlocks
        # the child waiting for a reader — visible as ffmpeg at 0% CPU with
        # tmp output growing at ~10 KB/s (real diagnosis 2026-05-21).
        "-nostats",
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
        "-filter_complex", fc,
        "-map", "[v_final]", "-map", "[out_a]",
        "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "18", "-preset", "medium",
        "-c:a", "aac", "-b:a", "192k",
        "-r", str(OUTPUT_FPS),
        # Speed-up shortens the reel: bound output to input / speed.
        "-t", f"{duration_s / speed}",
        "-f", "mp4",
        str(tmp_out),
    ]

    _log.info("compose_reel: spliced=%s -> %s (dur=%.3fs, %d captions)",
              spliced_p, out_p, duration_s, len(captions))
    try:
        subprocess.run(argv, capture_output=True, text=True, check=True, timeout=1200)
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
# CTA append — 2026-05-20
# ---------------------------------------------------------------------------
#
# Second ffmpeg pass that runs AFTER compose_reel. It trims the rendered
# reel at CTA_CUT_S and concatenates a pre-baked CTA clip (see
# scripts/build_format2_cta.sh + assets/smm/format2_cta.mp4). Decoupled from
# compose_reel for a small blast radius: the existing filter_complex
# (alphaextract, 5-way split, 6 phases, drawtext, setpts/atempo) is
# untouched, and the feature is trivially disabled by omitting
# brief.compositor.cta_clip_path.
#
# CLAUDE.md hard rule 2 ("one filter_complex pass") is about not letting
# Python touch frames per-clip; it does not forbid an additional ffmpeg-
# driven step. The compose_reel filter_complex is still one pass; this is
# a separate, gated, single-ffmpeg-invocation post-process.

CTA_CUT_S: float = 14.0
"""Trim the format-2 reel at this output-timeline second before appending
the CTA clip. The reel after compose_reel is on the output (sped-up)
timeline, so 14.0 here means 14.0 s of the final mp4 — no SPEED conversion
needed."""


def _build_cta_filter_complex(*, cut_s: float) -> str:
    """One-graph trim-and-concat for append_cta.

    Reel = input 0 (sped-up output of compose_reel). CTA = input 1. We trim
    both video and audio of input 0 at `cut_s` (which is already in the
    output timeline), pull input 1's full duration, and concat the two pairs
    into a single A+V stream.

    setpts=PTS-STARTPTS / asetpts=PTS-STARTPTS reset the trimmed-segment
    PTS to 0 so the concat filter sees both inputs starting at the same
    PTS baseline (concat requires that explicitly).
    """
    return (
        f"[0:v]trim=end={cut_s},setpts=PTS-STARTPTS[v0];"
        f"[0:a]atrim=end={cut_s},asetpts=PTS-STARTPTS[a0];"
        f"[1:v]setpts=PTS-STARTPTS[v1];"
        f"[1:a]asetpts=PTS-STARTPTS[a1];"
        f"[v0][a0][v1][a1]concat=n=2:v=1:a=1[v_out][a_out]"
    )


def append_cta(
    *,
    reel_path: Path,
    cta_path: Path,
    cut_s: float = CTA_CUT_S,
    out_path: Path,
) -> Path:
    """Trim `reel_path` to `cut_s` and concatenate `cta_path`.

    One ffmpeg call. Writes atomically via `out_path.tmp` + os.replace. It
    is safe to pass `out_path == reel_path` — the tmp file is the buffer.

    Args:
        reel_path: input reel (typically the output of compose_reel).
        cta_path:  pre-baked CTA clip (assets/smm/format2_cta.mp4).
        cut_s:     trim the reel at this many seconds of output time.
        out_path:  where the concatenated reel lands.

    Returns:
        Absolute path to the concatenated reel.

    Raises:
        Format2ComposeError on missing inputs, reel-shorter-than-cut,
        ffprobe failure, ffmpeg failure, or atomic-rename failure.
    """
    reel_p = Path(reel_path)
    cta_p = Path(cta_path)
    out_p = Path(out_path)

    if not reel_p.is_file():
        raise Format2ComposeError(f"reel does not exist: {reel_p}")
    if not cta_p.is_file():
        raise Format2ComposeError(f"cta clip does not exist: {cta_p}")

    # Sanity checks — fail loud rather than silently emit a malformed reel.
    reel_duration = _probe_duration_s(reel_p)
    cta_duration = _probe_duration_s(cta_p)
    if reel_duration < cut_s + 0.1:
        raise Format2ComposeError(
            f"reel duration {reel_duration:.3f}s is shorter than "
            f"cut_s={cut_s}s + 0.1s safety; refusing to render a near-empty cut"
        )
    if cta_duration < 1.0:
        raise Format2ComposeError(
            f"cta clip duration {cta_duration:.3f}s is < 1.0s — sanity check failed"
        )

    out_p.parent.mkdir(parents=True, exist_ok=True)
    tmp_out = out_p.with_suffix(out_p.suffix + ".tmp")
    fc = _build_cta_filter_complex(cut_s=cut_s)

    argv = [
        "ffmpeg", "-y", "-nostdin", "-hide_banner", "-loglevel", "error",
        # `-loglevel error` does NOT silence the libx264/aac `-stats` lines
        # that ffmpeg emits to stderr while encoding. Under capture_output=True
        # those still flow into a PIPE whose ~64 KB buffer fills and deadlocks
        # the child waiting for a reader — visible as ffmpeg at 0% CPU with
        # tmp output growing at ~10 KB/s (real diagnosis 2026-05-21).
        "-nostats",
        "-i", str(reel_p),
        "-i", str(cta_p),
        "-filter_complex", fc,
        "-map", "[v_out]", "-map", "[a_out]",
        # Match compose_reel's output spec so the seam is encode-clean.
        "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "18", "-preset", "medium",
        "-c:a", "aac", "-b:a", "192k",
        "-r", str(OUTPUT_FPS),
        # Explicit muxer — `.mp4.tmp` is not auto-detected (same bug
        # silence_trim hit; see sub-spec 03 fixup).
        "-f", "mp4",
        str(tmp_out),
    ]

    _log.info(
        "append_cta: reel=%s (%.3fs) + cta=%s (%.3fs) -> %s (cut_s=%.2f)",
        reel_p, reel_duration, cta_p, cta_duration, out_p, cut_s,
    )
    try:
        subprocess.run(argv, capture_output=True, text=True, check=True, timeout=1200)
    except (subprocess.SubprocessError, OSError) as e:
        if tmp_out.exists():
            try:
                tmp_out.unlink()
            except OSError:
                pass
        raise Format2ComposeError(f"ffmpeg append_cta failed for {out_p}: {e}") from e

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


def _build_filter_complex(*, captions: list["CaptionCue"], speed: float = SPEED) -> str:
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
    # input. The cropped speaker feeds the collage pip AND one pip per reveal
    # phase, so it must be `split` into a dedicated stream for each consumer —
    # otherwise only the first overlay (collage) gets the pip and every reveal
    # after the first renders a dangling input (the speaker's ceiling).
    reveal_shorts = [
        p.name.removeprefix("reveal_")
        for p in PHASE_TIMINGS
        if p.name not in ("collage", "fullscreen")
    ]
    # Pip display sizes come from PHASE_TIMINGS so the geometry has a single
    # source of truth (mirrored by overlays.PIP_HOLE_* for documentation).
    _collage_spec = next(p for p in PHASE_TIMINGS if p.name == "collage")
    _reveal_spec = next(
        p for p in PHASE_TIMINGS if p.name not in ("collage", "fullscreen")
    )
    _cw, _ch = _collage_spec.pip_scale_w, _collage_spec.pip_scale_h
    _rw, _rh = _reveal_spec.pip_scale_w, _reveal_spec.pip_scale_h
    # Reference layout (reel_format_2.mp4): the head+torso crop (324×576,
    # 9:16) is scaled undistorted to the reveal pip size (270×480, also
    # 9:16) and placed bottom-right — no transparent footroom pad.
    _reveal_pip = f"scale={_rw}:{_rh}"
    n_pip = 1 + len(reveal_shorts)  # collage + one per reveal phase
    if n_pip >= 2:
        split_labels = ["sc_collage"] + [f"sc_{s}" for s in reveal_shorts]
        parts.append(
            f"[spk_crop]split={n_pip}"
            + "".join(f"[{lbl}]" for lbl in split_labels)
        )
        parts.append(f"[sc_collage]scale={_cw}:{_ch}[pip_collage]")
        for s in reveal_shorts:
            parts.append(f"[sc_{s}]{_reveal_pip}[pip_{s}]")
    else:
        parts.append(f"[spk_crop]scale={_cw}:{_ch}[pip_collage]")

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

    # Global speed-up: retime the fully composited video + audio by `speed`
    # so every phase, fade and caption window scales uniformly and stays in
    # A/V sync. setpts drops PTS; atempo preserves pitch. Defaults to the
    # SPEED module constant when the caller doesn't override (preserves the
    # historical 1.25× output for callers that haven't been updated).
    parts.append(f"[v_comp]setpts=PTS/{speed}[v_final]")
    parts.append(f"[0:a]atempo={speed}[out_a]")
    return ";".join(parts)
