"""Command-line interface for the creative-pipeline project.

Usage
-----
    python -m src render --script "voiceover text" --clips a.mp4 b.mp4 [options]
    python -m src test-ffmpeg

Commands
--------
render
    Render a video from a script, clips, voiceover and captions.

    Required:
        --script TEXT           Voiceover script text.
        --clips PATH [PATH …]   One or more video clip paths.

    Optional:
        --voice-id ID           ElevenLabs voice ID (default: "default").
        --style NAME            Caption style preset (default: bold_white).
                                Choices: bold_white, yellow_highlight,
                                         minimal_clean, word_highlight.
        --transition NAME       xfade transition name (e.g. fade, dissolve).
        --transition-duration S Transition duration in seconds (default: 1.0).
        --transition-audio PATH Audio file to play during transition.
        --resolution WxH        Output resolution (default: 1080x1920).
        --output PATH           Output file path (default: output/final.mp4).

test-ffmpeg
    Smoke-test that ffmpeg is available and xfade is supported.

Examples
--------
    python -m src render --script "my script text" --clips clip1.mp4 clip2.mp4
    python -m src render --script "short script" --clips a.mp4 b.mp4 --style yellow_highlight \\
        --transition fade --transition-duration 0.5 --output out/video.mp4
    python -m src test-ffmpeg
"""
from __future__ import annotations

import argparse
import platform
import subprocess
import sys
import tempfile
from pathlib import Path

from src.captions.ass_generator import CaptionStyle
from src.ffmpeg.transitions import TransitionEffect, TransitionType, get_available_transitions

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

_MINIMAL_ASS = """\
[Script Info]
Title: Test
ScriptType: v4.00+
PlayResX: 1080
PlayResY: 1920

[V4+ Styles]
Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, BackColour, Bold, Italic, Underline, StrikeOut, ScaleX, ScaleY, Spacing, Angle, BorderStyle, Outline, Shadow, Alignment, MarginL, MarginR, MarginV, Encoding
Style: Default,Arial,48,&H00FFFFFF,&H00FFFFFF,&H00000000,&H00000000,0,0,0,0,100,100,0,0,1,2,0,2,0,0,50,1

[Events]
Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text
Dialogue: 0,0:00:00.00,0:00:03.00,Default,,0,0,0,,Test subtitle
"""

# ---------------------------------------------------------------------------
# Style map
# ---------------------------------------------------------------------------

STYLE_MAP: dict[str, CaptionStyle] = {
    "bold_white": CaptionStyle.BOLD_WHITE,
    "yellow_highlight": CaptionStyle.YELLOW_HIGHLIGHT,
    "minimal_clean": CaptionStyle.MINIMAL_CLEAN,
    "word_highlight": CaptionStyle.WORD_HIGHLIGHT,
}


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def parse_resolution(value: str) -> tuple[int, int]:
    """Parse a resolution string of the form 'WxH' into a (width, height) tuple.

    Raises ValueError if the format is invalid or components are not integers.
    """
    parts = value.split("x")
    if len(parts) != 2:
        raise ValueError(
            f"Invalid resolution {value!r}. Expected format 'WxH', e.g. '1080x1920'."
        )
    try:
        width = int(parts[0])
        height = int(parts[1])
    except ValueError as exc:
        raise ValueError(
            f"Invalid resolution {value!r}. Width and height must be integers."
        ) from exc
    return (width, height)


def resolve_style(name: str) -> CaptionStyle:
    """Return the CaptionStyle preset for *name*.

    Raises ValueError listing available styles when the name is not found.
    """
    style = STYLE_MAP.get(name)
    if style is None:
        available = ", ".join(sorted(STYLE_MAP))
        raise ValueError(f"unknown style {name!r}. Available: {available}")
    return style


def resolve_transition(name: str) -> TransitionType:
    """Return the TransitionType enum member for *name*.

    NONE is excluded from the available list shown in the error message.
    Raises ValueError when the name is not a valid transition.
    """
    try:
        transition = TransitionType(name)
    except ValueError as exc:
        available = ", ".join(get_available_transitions())
        raise ValueError(f"unknown transition {name!r}. Available: {available}") from exc
    if transition is TransitionType.NONE:
        available = ", ".join(get_available_transitions())
        raise ValueError(f"unknown transition {name!r}. Available: {available}")
    return transition


# ---------------------------------------------------------------------------
# Argument parser
# ---------------------------------------------------------------------------


def build_parser() -> argparse.ArgumentParser:
    """Build and return the top-level argument parser."""
    parser = argparse.ArgumentParser(
        prog="creative-pipeline",
        description="Generate creative video content with voiceovers and captions.",
    )
    subparsers = parser.add_subparsers(dest="command", metavar="COMMAND")
    subparsers.required = True

    # -- render subcommand ---------------------------------------------------
    render_parser = subparsers.add_parser(
        "render",
        help="Render a video from script, clips and voiceover.",
    )
    render_parser.add_argument(
        "--script",
        required=True,
        metavar="TEXT",
        help="Voiceover script text.",
    )
    render_parser.add_argument(
        "--clips",
        required=True,
        nargs="+",
        metavar="PATH",
        help="One or more video clip paths.",
    )
    render_parser.add_argument(
        "--voice-id",
        default="default",
        metavar="ID",
        help="ElevenLabs voice ID (default: %(default)s).",
    )
    render_parser.add_argument(
        "--style",
        default="bold_white",
        metavar="NAME",
        help=(
            "Caption style preset. Choices: "
            + ", ".join(sorted(STYLE_MAP))
            + " (default: %(default)s)."
        ),
    )
    render_parser.add_argument(
        "--transition",
        default=None,
        metavar="NAME",
        help="xfade transition name, e.g. fade, dissolve (default: none / hard cut).",
    )
    render_parser.add_argument(
        "--transition-duration",
        type=float,
        default=1.0,
        metavar="S",
        help="Transition duration in seconds (default: %(default)s).",
    )
    render_parser.add_argument(
        "--transition-audio",
        default=None,
        nargs="+",
        metavar="PATH",
        help="Audio file(s) to play during transitions. One file = same for all, N files = one per transition.",
    )
    render_parser.add_argument(
        "--keep-clip-audio",
        action="store_true",
        default=False,
        help="Preserve and crossfade original clip audio across transitions (default: off).",
    )
    render_parser.add_argument(
        "--resolution",
        default="1080x1920",
        metavar="WxH",
        help="Output resolution (default: %(default)s).",
    )
    render_parser.add_argument(
        "--output",
        default="output/final.mp4",
        metavar="PATH",
        help="Output file path (default: %(default)s).",
    )

    # -- test-ffmpeg subcommand ----------------------------------------------
    subparsers.add_parser(
        "test-ffmpeg",
        help="Smoke-test that ffmpeg is available and xfade is supported.",
    )

    return parser


# ---------------------------------------------------------------------------
# Command handlers (stubs)
# ---------------------------------------------------------------------------


def cmd_render(args: argparse.Namespace) -> None:
    """Validate inputs, run Stage1Pipeline, print summary."""
    # Validate clips exist
    clip_paths = [Path(c) for c in args.clips]
    for clip in clip_paths:
        if not clip.exists():
            print(f"Error: clip not found: {clip}", file=sys.stderr)
            sys.exit(1)

    # Validate style
    try:
        style = resolve_style(args.style)
    except ValueError as exc:
        print(f"Error: {exc}", file=sys.stderr)
        sys.exit(1)

    # Validate transition
    transition = None
    if args.transition is not None:
        try:
            tt = resolve_transition(args.transition)
        except ValueError as exc:
            print(f"Error: {exc}", file=sys.stderr)
            sys.exit(1)
        transition = TransitionEffect(name=tt, duration=args.transition_duration)

    # Validate transition audio
    sfx_paths = None
    if args.transition_audio is not None:
        sfx_paths = [Path(p) for p in args.transition_audio]
        for audio_path in sfx_paths:
            if not audio_path.exists():
                print(f"Error: transition audio not found: {audio_path}", file=sys.stderr)
                sys.exit(1)
        if args.transition is None:
            print("Warning: --transition-audio ignored: no --transition specified", file=sys.stderr)
            sfx_paths = None
        elif len(sfx_paths) != 1 and len(sfx_paths) != len(args.clips) - 1:
            n_transitions = len(args.clips) - 1
            print(
                f"Error: transition audio count ({len(sfx_paths)}) must be 1 or "
                f"match transition count ({n_transitions})",
                file=sys.stderr,
            )
            sys.exit(1)

    # Validate keep-clip-audio
    keep_clip_audio = args.keep_clip_audio
    if keep_clip_audio and args.transition is None:
        print("Warning: --keep-clip-audio ignored: no --transition specified", file=sys.stderr)
        keep_clip_audio = False

    # Validate resolution
    try:
        resolution = parse_resolution(args.resolution)
    except ValueError as exc:
        print(f"Error: {exc}", file=sys.stderr)
        sys.exit(1)

    # Build brief and run pipeline
    from src.pipeline.stage1 import RenderBrief, Stage1Pipeline

    brief = RenderBrief(
        script_text=args.script,
        clip_paths=clip_paths,
        voice_id=args.voice_id,
        caption_style=style,
        resolution=resolution,
        transition=transition,
        output_path=Path(args.output),
        sfx_paths=sfx_paths,
        keep_clip_audio=keep_clip_audio,
    )

    try:
        pipeline = Stage1Pipeline()
        result = pipeline.render(brief)
    except Exception as exc:
        print(f"Error: {exc}", file=sys.stderr)
        sys.exit(1)

    print(f"\nRender complete!")
    print(f"  Output:      {result.output_path}")
    print(f"  Duration:    {result.duration:.2f}s")
    print(f"  VO cost:     ${result.voiceover_cost:.4f}")
    print(f"  Render time: {result.render_time_seconds:.1f}s")


def cmd_test_ffmpeg() -> None:
    """Check that ffmpeg, ffprobe, and libass are available."""
    all_ok = True

    # Check 1: ffmpeg
    try:
        result = subprocess.run(["ffmpeg", "-version"], capture_output=True, text=True)
        if result.returncode == 0:
            version_line = result.stdout.split("\n")[0]
            print(f"ffmpeg: OK ({version_line})")
        else:
            print("ffmpeg: FAIL - not found or not executable")
            all_ok = False
    except FileNotFoundError:
        print("ffmpeg: FAIL - not found or not executable")
        all_ok = False

    # Check 2: ffprobe
    try:
        result = subprocess.run(["ffprobe", "-version"], capture_output=True, text=True)
        if result.returncode == 0:
            version_line = result.stdout.split("\n")[0]
            print(f"ffprobe: OK ({version_line})")
        else:
            print("ffprobe: FAIL - not found or not executable")
            all_ok = False
    except FileNotFoundError:
        print("ffprobe: FAIL - not found or not executable")
        all_ok = False

    # Check 3: libass (generate test video + burn subtitles)
    try:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            test_video = tmp_dir / "test.mp4"
            test_ass = tmp_dir / "test.ass"
            test_output = tmp_dir / "test_sub.mp4"

            # Generate 3s solid-color test video
            gen_result = subprocess.run(
                [
                    "ffmpeg", "-y", "-f", "lavfi",
                    "-i", "color=c=blue:s=1080x1920:d=3",
                    "-c:v", "libx264", "-pix_fmt", "yuv420p",
                    str(test_video),
                ],
                capture_output=True, text=True,
            )
            if gen_result.returncode != 0:
                print("libass: FAIL - could not generate test video")
                all_ok = False
            else:
                test_ass.write_text(_MINIMAL_ASS, encoding="utf-8")

                burn_result = subprocess.run(
                    [
                        "ffmpeg", "-y",
                        "-i", str(test_video),
                        "-vf", f"ass={test_ass}",
                        "-c:v", "libx264", "-c:a", "copy",
                        str(test_output),
                    ],
                    capture_output=True, text=True,
                )
                if burn_result.returncode == 0:
                    print("libass: OK")
                else:
                    print("libass: FAIL - ffmpeg not compiled with libass support")
                    if platform.system() == "Darwin":
                        print("  Install: brew install homebrew-ffmpeg/ffmpeg/ffmpeg")
                    else:
                        print("  Install: sudo apt install libass-dev && rebuild ffmpeg with --enable-libass")
                    all_ok = False
    except FileNotFoundError:
        print("libass: FAIL - ffmpeg not found")
        all_ok = False

    if all_ok:
        print("\nAll checks passed!")
    else:
        sys.exit(1)


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------


def main() -> None:
    """Parse arguments and dispatch to the appropriate command handler."""
    parser = build_parser()
    args = parser.parse_args()

    if args.command == "render":
        cmd_render(args)
    elif args.command == "test-ffmpeg":
        cmd_test_ffmpeg()


if __name__ == "__main__":
    main()
