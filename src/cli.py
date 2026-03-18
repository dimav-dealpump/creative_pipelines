"""Command-line interface for the creative-pipeline project.

Usage
-----
    python -m src render --script script.txt --clips a.mp4 b.mp4 [options]
    python -m src test-ffmpeg

Commands
--------
render
    Render a video from a script, clips, voiceover and captions.

    Required:
        --script PATH           Path to the script text file.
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
    python -m src render --script my_script.txt --clips clip1.mp4 clip2.mp4
    python -m src render --script s.txt --clips a.mp4 b.mp4 --style yellow_highlight \\
        --transition fade --transition-duration 0.5 --output out/video.mp4
    python -m src test-ffmpeg
"""
from __future__ import annotations

import argparse

from src.captions.ass_generator import CaptionStyle
from src.ffmpeg.transitions import TransitionType, get_available_transitions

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
        metavar="PATH",
        help="Path to the script text file.",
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
        metavar="PATH",
        help="Audio file to play during transition.",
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
    """Render the video (stub)."""
    pass


def cmd_test_ffmpeg() -> None:
    """Smoke-test ffmpeg availability (stub)."""
    pass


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
