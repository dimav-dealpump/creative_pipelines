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
        --background-music PATH Background music file or 'random' (default: none).
        --music-volume V        Music volume 0.0-1.0 (default: 0.2).
        --music-no-duck         Disable voiceover ducking.
        --music-no-loop         Disable music looping.
        --music-fade S          Fade in/out duration in seconds (default: 2.0).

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
import logging
import platform
import subprocess
import sys
import tempfile
from pathlib import Path

from src.captions.ass_generator import CAPTION_PRESETS, CaptionStyle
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

STYLE_MAP = CAPTION_PRESETS  # alias for backward compatibility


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


def resolve_music_path(raw: str) -> Path | None:
    """Resolve a --background-music argument to a file path.

    Accepts a file path or "random" (picks from assets/music/).
    Returns None if random and no files available.
    Raises FileNotFoundError if explicit path doesn't exist.
    """
    import random as _random
    from src.ffmpeg.music_mixer import discover_music

    if raw.lower() == "random":
        available = discover_music()
        if not available:
            print("Warning: --background-music random but no MP3 files in assets/music/", file=sys.stderr)
            return None
        choice = _random.choice(available)
        print(f"Selected random music: {choice.name}")
        return choice

    path = Path(raw)
    if not path.exists():
        raise FileNotFoundError(f"background music not found: {path}")
    return path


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
        "--tts-model",
        default="eleven_v3",
        choices=["eleven_v3", "eleven_multilingual_v2"],
        help="ElevenLabs TTS model (default: %(default)s).",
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
        "--background-music",
        default=None,
        metavar="PATH",
        help="Background music file, or 'random' to pick from assets/music/ (default: none).",
    )
    render_parser.add_argument(
        "--music-volume",
        type=float,
        default=0.2,
        metavar="V",
        help="Music volume 0.0-1.0 relative to voiceover (default: %(default)s).",
    )
    render_parser.add_argument(
        "--music-no-duck",
        action="store_true",
        default=False,
        help="Disable automatic music ducking under voiceover.",
    )
    render_parser.add_argument(
        "--music-no-loop",
        action="store_true",
        default=False,
        help="Disable music looping (fade out when track ends).",
    )
    render_parser.add_argument(
        "--music-fade",
        type=float,
        default=2.0,
        metavar="S",
        help="Music fade in/out duration in seconds (default: %(default)s).",
    )
    render_parser.add_argument(
        "--music-trim-start", type=float, default=0.0,
        help="Start time in seconds for music trim (default: 0.0).",
    )
    render_parser.add_argument(
        "--music-trim-end", type=float, default=None,
        help="End time in seconds for music trim (default: end of track).",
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

    # -- generate subcommand -------------------------------------------------
    gen_parser = subparsers.add_parser(
        "generate",
        help="Generate a video ad from a creative brief.",
    )
    gen_parser.add_argument("--brief", default=None, help="Single brief text (LLM splits into hook/body/cta).")
    gen_parser.add_argument("--hook", default=None, help="Hook text (alternative to --brief).")
    gen_parser.add_argument("--body", default=None, help="Body text (alternative to --brief).")
    gen_parser.add_argument("--cta", default=None, help="CTA text (alternative to --brief).")
    gen_parser.add_argument("--direction", default="", help="Creative direction.")
    gen_parser.add_argument("--platform", default="meta", help="Target platform (default: %(default)s).")
    gen_parser.add_argument("--style-consistency", type=float, default=0.05, help="Style consistency 0.0-1.0 (default: %(default)s).")
    gen_parser.add_argument("--anchor-mode", default="first_clip", help="Style anchor mode (default: %(default)s).")
    gen_parser.add_argument("--transition", default=None, help="Transition effect name.")
    gen_parser.add_argument("--transition-duration", type=float, default=0.5, help="Transition duration (default: %(default)s).")
    gen_parser.add_argument("--duration", type=int, default=30, help="Target duration in seconds (default: %(default)s).")
    gen_parser.add_argument(
        "--caption-style", default="bold_white",
        help="Caption style preset: bold_white, yellow_highlight, minimal_clean, "
             "word_highlight, big_center_white, big_center_yellow, big_center_highlight, "
             "tiktok_classic, reels_bold, neon_pop, minimal_dark, subtitle_bar "
             "(default: %(default)s).",
    )
    gen_parser.add_argument("--voice-id", default="default", help="ElevenLabs voice ID (default: %(default)s).")
    gen_parser.add_argument(
        "--tts-model",
        default="eleven_v3",
        choices=["eleven_v3", "eleven_multilingual_v2"],
        help="ElevenLabs TTS model (default: %(default)s).",
    )
    gen_parser.add_argument("--output", default="output/generated_ad.mp4", help="Output path (default: %(default)s).")
    gen_parser.add_argument("--max-asset-duration", type=float, default=5.0, help="Max asset clip duration in seconds for selection (default: %(default)s).")
    gen_parser.add_argument("--tags", default=None, help="Comma-separated tags to filter assets (e.g. fashion,beauty).")
    gen_parser.add_argument("--background-music", default=None, help="Background music file or 'random' (default: none).")
    gen_parser.add_argument("--music-volume", type=float, default=0.2, help="Music volume 0.0-1.0 (default: %(default)s).")
    gen_parser.add_argument("--music-no-duck", action="store_true", default=False, help="Disable music ducking.")
    gen_parser.add_argument("--music-no-loop", action="store_true", default=False, help="Disable music looping.")
    gen_parser.add_argument("--music-fade", type=float, default=2.0, help="Music fade in/out seconds (default: %(default)s).")
    gen_parser.add_argument("--music-trim-start", type=float, default=0.0, help="Start time in seconds for music trim (default: 0.0).")
    gen_parser.add_argument("--music-trim-end", type=float, default=None, help="End time in seconds for music trim (default: end of track).")
    gen_parser.add_argument(
        "--cut-rhythm",
        type=float,
        default=None,
        metavar="SECONDS",
        help="Target average cut length in seconds (e.g. 1.0 for fast UGC, 2.5 for calm). "
             "Default: off (plays full clips). Valid range: 0.3-5.0.",
    )
    gen_parser.add_argument(
        "--verbatim",
        action="store_true",
        default=False,
        help="Use --hook/--body/--cta as the spoken script (no LLM rewrite). "
             "Requires --tts-model eleven_v3. LLM adds V3 audio tags and "
             "visual search queries but does not change any spoken word.",
    )

    # -- assets subcommand ---------------------------------------------------
    assets_parser = subparsers.add_parser("assets", help="Asset library management.")
    assets_sub = assets_parser.add_subparsers(dest="assets_command", metavar="SUBCOMMAND")
    assets_sub.required = True
    assets_sub.add_parser("stats", help="Show asset library statistics.")

    # assets generations
    gen_parser = assets_sub.add_parser("generations", help="List tracked video generations.")
    gen_parser.add_argument("--status", default=None, help="Filter by status (draft/approved/rejected).")
    gen_parser.add_argument("--platform", default=None, help="Filter by platform.")
    gen_parser.add_argument("--limit", type=int, default=20, help="Max results (default: %(default)s).")

    # -- assets ingest subcommand --------------------------------------------
    ingest_parser = assets_sub.add_parser("ingest", help="Ingest video assets.")
    ingest_sub = ingest_parser.add_subparsers(dest="ingest_command", metavar="SUBCOMMAND")
    ingest_sub.required = True

    # assets ingest file
    ingest_file_parser = ingest_sub.add_parser("file", help="Ingest a single video file.")
    ingest_file_parser.add_argument("path", help="Path to video file.")
    ingest_file_parser.add_argument("--scene-type", default=None, help="Scene type label.")
    ingest_file_parser.add_argument("--tags", nargs="+", default=None, help="Tags for scenes.")
    ingest_file_parser.add_argument("--threshold", type=float, default=27.0, help="Scene detection threshold (default: %(default)s).")
    ingest_file_parser.add_argument("--source", default=None, help="Source attribution.")
    ingest_file_parser.add_argument("--max-scene-duration", type=float, default=5.0, help="Max scene clip duration in seconds (default: %(default)s).")
    ingest_file_parser.add_argument("--min-scene-duration", type=float, default=1.0, help="Min scene clip duration in seconds; shorter scenes merged with neighbor (default: %(default)s).")
    ingest_file_parser.add_argument("--verbose", action="store_true", default=False, help="Enable verbose logging.")

    # assets ingest directory
    ingest_dir_parser = ingest_sub.add_parser("directory", help="Ingest all videos in a directory.")
    ingest_dir_parser.add_argument("path", help="Path to directory.")
    ingest_dir_parser.add_argument("--recursive", action="store_true", default=False, help="Recurse into subdirectories.")
    ingest_dir_parser.add_argument("--scene-type", default=None, help="Scene type label.")
    ingest_dir_parser.add_argument("--tags", nargs="+", default=None, help="Tags for scenes.")
    ingest_dir_parser.add_argument("--threshold", type=float, default=27.0, help="Scene detection threshold (default: %(default)s).")
    ingest_dir_parser.add_argument("--source", default=None, help="Source attribution.")
    ingest_dir_parser.add_argument("--max-scene-duration", type=float, default=5.0, help="Max scene clip duration in seconds (default: %(default)s).")
    ingest_dir_parser.add_argument("--min-scene-duration", type=float, default=1.0, help="Min scene clip duration in seconds; shorter scenes merged with neighbor (default: %(default)s).")
    ingest_dir_parser.add_argument("--verbose", action="store_true", default=False, help="Enable verbose logging.")

    # assets ingest precut
    ingest_precut_parser = ingest_sub.add_parser("precut", help="Ingest pre-cut clips (no scene detection).")
    ingest_precut_parser.add_argument("path", help="Path to directory of clips.")
    ingest_precut_parser.add_argument("--tags", nargs="+", default=None, help="Tags for clips.")
    ingest_precut_parser.add_argument("--source", default=None, help="Source attribution.")
    ingest_precut_parser.add_argument("--max-scene-duration", type=float, default=5.0, help="Max clip duration in seconds (default: %(default)s).")
    ingest_precut_parser.add_argument("--min-scene-duration", type=float, default=1.0, help="Min clip duration in seconds; shorter clips merged with neighbor (default: %(default)s).")
    ingest_precut_parser.add_argument("--verbose", action="store_true", default=False, help="Enable verbose logging.")

    # assets ingest reingest
    ingest_reingest_parser = ingest_sub.add_parser("reingest", help="Re-ingest a source video with new threshold.")
    ingest_reingest_parser.add_argument("source_video_id", help="UUID of the source video.")
    ingest_reingest_parser.add_argument("--threshold", type=float, default=27.0, help="New scene detection threshold (default: %(default)s).")
    ingest_reingest_parser.add_argument("--verbose", action="store_true", default=False, help="Enable verbose logging.")

    # assets backfill-captions
    backfill_cap = assets_sub.add_parser(
        "backfill-captions",
        help="Backfill LLM captions for assets that have none",
    )
    backfill_cap.add_argument("--limit", type=int, default=None, help="Cap the number of assets processed")
    backfill_cap.add_argument("--batch-size", type=int, default=50)
    backfill_cap.add_argument("--dry-run", action="store_true", help="Report count + est. cost, no LLM calls")
    backfill_cap.set_defaults(func=_cmd_assets_backfill_captions)

    # assets tags add
    tags_parser = assets_sub.add_parser("tags", help="Manage asset tags.")
    tags_sub = tags_parser.add_subparsers(dest="tags_command", metavar="SUBCOMMAND")
    tags_sub.required = True

    tags_add_parser = tags_sub.add_parser("add", help="Add tags to assets by source video or filename pattern.")
    tags_add_parser.add_argument("tags", nargs="+", help="Tags to add.")
    tags_add_parser.add_argument("--source-video", default=None, help="Source video UUID.")
    tags_add_parser.add_argument("--filename-like", default=None, help="SQL LIKE pattern for asset filenames (e.g. '%%Amazon_UGC%%').")
    tags_add_parser.add_argument("--verbose", action="store_true", default=False, help="Enable verbose logging.")

    # -- drive subcommand ---------------------------------------------------
    drive_parser = subparsers.add_parser("drive", help="Google Drive integration.")
    drive_sub = drive_parser.add_subparsers(dest="drive_command", metavar="SUBCOMMAND")
    drive_sub.required = True

    # drive auth
    drive_sub.add_parser("auth", help="Authenticate with Google Drive.")

    # drive ls
    drive_ls_parser = drive_sub.add_parser("ls", help="List videos in Drive folder.")
    drive_ls_parser.add_argument("--folder", default=None, help="Drive folder ID (default: config).")
    drive_ls_parser.add_argument("--recursive", action="store_true", default=False, help="Recurse into subfolders.")

    # drive folders
    drive_folders_parser = drive_sub.add_parser("folders", help="List subfolders in Drive folder.")
    drive_folders_parser.add_argument("--folder", default=None, help="Parent folder ID (default: config).")

    # drive ingest
    drive_ingest_parser = drive_sub.add_parser("ingest", help="Ingest a single video from Drive.")
    drive_ingest_parser.add_argument("--file", required=True, help="Google Drive file ID.")
    drive_ingest_parser.add_argument("--threshold", type=float, default=27.0, help="Scene detection threshold (default: %(default)s).")
    drive_ingest_parser.add_argument("--force", action="store_true", default=False, help="Force re-ingest even if already ingested.")
    drive_ingest_parser.add_argument("--scene-type", default=None, help="Scene type label.")
    drive_ingest_parser.add_argument("--tags", nargs="+", default=None, help="Tags for scenes.")
    drive_ingest_parser.add_argument("--source", default=None, help="Source attribution.")
    drive_ingest_parser.add_argument("--max-scene-duration", type=float, default=5.0, help="Max scene clip duration in seconds (default: %(default)s).")
    drive_ingest_parser.add_argument("--min-scene-duration", type=float, default=1.0, help="Min scene clip duration in seconds; shorter scenes merged with neighbor (default: %(default)s).")
    drive_ingest_parser.add_argument("--verbose", action="store_true", default=False, help="Enable verbose logging.")

    # drive ingest-folder
    drive_ingest_folder_parser = drive_sub.add_parser("ingest-folder", help="Ingest all new videos from Drive folder.")
    drive_ingest_folder_parser.add_argument("--folder", default=None, help="Drive folder ID (default: config).")
    drive_ingest_folder_parser.add_argument("--recursive", action="store_true", default=False, help="Recurse into subfolders.")
    drive_ingest_folder_parser.add_argument("--threshold", type=float, default=27.0, help="Scene detection threshold (default: %(default)s).")
    drive_ingest_folder_parser.add_argument("--scene-type", default=None, help="Scene type label.")
    drive_ingest_folder_parser.add_argument("--tags", nargs="+", default=None, help="Tags for scenes.")
    drive_ingest_folder_parser.add_argument("--source", default=None, help="Source attribution.")
    drive_ingest_folder_parser.add_argument("--max-scene-duration", type=float, default=5.0, help="Max scene clip duration in seconds (default: %(default)s).")
    drive_ingest_folder_parser.add_argument("--min-scene-duration", type=float, default=1.0, help="Min scene clip duration in seconds; shorter scenes merged with neighbor (default: %(default)s).")
    drive_ingest_folder_parser.add_argument("--verbose", action="store_true", default=False, help="Enable verbose logging.")

    # drive reingest
    drive_reingest_parser = drive_sub.add_parser("reingest", help="Re-download and re-process a Drive-sourced video.")
    drive_reingest_parser.add_argument("--source-id", required=True, help="UUID of the source video.")
    drive_reingest_parser.add_argument("--threshold", type=float, default=27.0, help="New scene detection threshold (default: %(default)s).")
    drive_reingest_parser.add_argument("--verbose", action="store_true", default=False, help="Enable verbose logging.")

    # -- backfill-keyframes subcommand -----------------------------------------
    backfill_parser = subparsers.add_parser(
        "backfill-keyframes",
        help="Backfill keyframe embeddings for existing assets.",
    )
    backfill_parser.add_argument(
        "--num-frames", type=int, default=5,
        help="Number of keyframes per asset (default: %(default)s).",
    )
    backfill_parser.add_argument("-v", "--verbose", action="store_true")
    backfill_parser.set_defaults(func=cmd_backfill_keyframes)

    # -- backfill-faces subcommand --------------------------------------------
    backfill_faces_parser = subparsers.add_parser(
        "backfill-faces",
        help="Detect faces on existing assets that have no character links yet.",
    )
    backfill_faces_parser.add_argument("-v", "--verbose", action="store_true")
    backfill_faces_parser.set_defaults(func=cmd_backfill_faces)

    # -- prune-orphaned subcommand -------------------------------------------
    prune_parser = subparsers.add_parser(
        "prune-orphaned",
        help=(
            "Delete DB rows for assets and source_videos whose files are "
            "missing on disk. Dry-run by default; pass --execute to delete."
        ),
    )
    prune_parser.add_argument(
        "--execute",
        action="store_true",
        help="Actually delete orphaned rows (default is dry-run).",
    )
    prune_parser.add_argument("-v", "--verbose", action="store_true")
    prune_parser.set_defaults(func=cmd_prune_orphaned)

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

    # Resolve background music
    music_path = None
    if args.background_music:
        try:
            music_path = resolve_music_path(args.background_music)
        except FileNotFoundError as exc:
            print(f"Error: {exc}", file=sys.stderr)
            sys.exit(1)

    # Build brief and run pipeline
    from src.pipeline.stage1 import RenderBrief, Stage1Pipeline

    brief = RenderBrief(
        script_text=args.script,
        clip_paths=clip_paths,
        voice_id=args.voice_id,
        tts_model=args.tts_model,
        caption_style=style,
        resolution=resolution,
        transitions=[transition] * (len(clip_paths) - 1) if transition and len(clip_paths) > 1 else None,
        output_path=Path(args.output),
        sfx_paths=sfx_paths,
        keep_clip_audio=keep_clip_audio,
        background_music_path=music_path,
        music_volume=args.music_volume,
        music_fade_in=args.music_fade,
        music_fade_out=args.music_fade,
        music_loop=not args.music_no_loop,
        music_duck=not args.music_no_duck,
        music_trim_start=args.music_trim_start,
        music_trim_end=args.music_trim_end,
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


def cmd_generate(args: argparse.Namespace) -> None:
    """Build CreativeBrief, run Stage2Pipeline, print summary."""
    from src.pipeline.brief_processor import CreativeBrief
    from src.pipeline.stage2 import Stage2Pipeline

    if not args.brief and not args.hook:
        print("Error: provide either --brief or --hook/--body/--cta", file=sys.stderr)
        sys.exit(1)

    # Parse tags
    tag_list = []
    if args.tags:
        tag_list = [t.strip() for t in args.tags.split(",") if t.strip()]

    # Resolve background music
    music_path = None
    if args.background_music:
        try:
            music_path = resolve_music_path(args.background_music)
        except FileNotFoundError as exc:
            print(f"Error: {exc}", file=sys.stderr)
            sys.exit(1)

    try:
        brief = CreativeBrief(
            brief_text=args.brief,
            hook_text=args.hook or "",
            body_text=args.body or "",
            cta_text=args.cta or "",
            creative_direction=args.direction,
            platform=args.platform,
            duration_target=args.duration,
            style_consistency=args.style_consistency,
            style_anchor_mode=args.anchor_mode,
            default_transition=args.transition,
            default_transition_duration=args.transition_duration,
            voice_id=args.voice_id,
            tts_model=args.tts_model,
            caption_style=args.caption_style,
            output_path=Path(args.output),
            tags=tag_list,
            background_music_path=music_path,
            music_volume=args.music_volume,
            music_fade_in=args.music_fade,
            music_fade_out=args.music_fade,
            music_loop=not args.music_no_loop,
            music_duck=not args.music_no_duck,
            music_trim_start=args.music_trim_start,
            music_trim_end=args.music_trim_end,
            target_cut_duration=args.cut_rhythm,
            verbatim=args.verbatim,
        )
    except ValueError as exc:
        print(f"Error: {exc}", file=sys.stderr)
        sys.exit(1)

    try:
        from src.pipeline.asset_selector import AssetSelector
        selector = AssetSelector(max_asset_duration=args.max_asset_duration)
        pipeline = Stage2Pipeline(asset_selector=selector)
        try:
            result = pipeline.render(brief)
        finally:
            pipeline.close()
    except Exception as exc:
        print(f"Error: {exc}", file=sys.stderr)
        sys.exit(1)

    # Count unique source videos
    source_ids = {a.source_video_id for a in result.selected_assets}

    # Coherence label
    score = result.style_coherence_score
    if score >= 0.8:
        label = "excellent"
    elif score >= 0.7:
        label = "good"
    elif score >= 0.5:
        label = "mixed"
    else:
        label = "inconsistent"

    print(f"\n=== Generated Ad ===")
    print(f"Output: {result.output_path}")
    print(f"Duration: {result.duration:.1f}s")
    print(f"Assets used: {len(result.selected_assets)} (from {len(source_ids)} source videos)")
    print(f"Style coherence: {score:.2f} ({label})")
    print(f"\nSegment breakdown:")
    for bd in result.segment_breakdown:
        print(f"  {bd.segment_type:<5} — {bd.duration:.1f}s, {bd.asset_count} clip{'s' if bd.asset_count != 1 else ''}, content={bd.avg_content_score:.2f}, style={bd.avg_style_score:.2f}")
    print(f"\nCosts:")
    print(f"  Brief processing: ${result.brief_processing_cost:.3f}")
    print(f"  Voiceover: ${result.voiceover_cost:.3f}")
    print(f"  Total: ${result.total_cost:.3f}")
    print(f"\nRender time: {result.render_time_seconds:.1f}s")


def cmd_assets_generations(args: argparse.Namespace) -> None:
    """List tracked video generations."""
    from src.assets.database import AssetDatabase
    from src.config import settings

    database = AssetDatabase(settings.database_url)
    try:
        database.migrate()
        videos = database.list_generated_videos(
            status=args.status, platform=args.platform, limit=args.limit,
        )
        if not videos:
            print("No generations found.")
            return

        print(f"{'ID':<36}  {'Status':<10}  {'Platform':<10}  {'Duration':>8}  "
              f"{'Coherence':>9}  {'Cost':>6}  {'Created'}")
        print("-" * 110)
        for v in videos:
            dur = f"{v.actual_duration:.1f}s" if v.actual_duration is not None else "—"
            coh = f"{v.style_coherence:.2f}" if v.style_coherence is not None else "—"
            cost = f"${v.total_cost:.3f}" if v.total_cost is not None else "—"
            created = v.created_at.strftime("%Y-%m-%d %H:%M") if v.created_at else "—"
            print(f"{v.id}  {v.status:<10}  {v.platform:<10}  {dur:>8}  "
                  f"{coh:>9}  {cost:>6}  {created}")

        print(f"\nTotal: {len(videos)} generation(s)")
    finally:
        try:
            database.close()
        except Exception:
            pass


def cmd_assets_stats() -> None:
    """Show asset library statistics."""
    from src.assets.database import AssetDatabase
    from src.assets.embeddings import EmbeddingService
    from src.assets.ingest import AssetIngestor
    from src.config import settings

    database = AssetDatabase(settings.database_url)
    try:
        database.migrate()
        embedding_service = EmbeddingService()
        ingestor = AssetIngestor(database, embedding_service, settings.assets_dir)

        try:
            stats = ingestor.get_storage_stats()
        except FileNotFoundError:
            print("No assets directory found. Run 'ingest' first.", file=sys.stderr)
            return

        source_count = database.count_source_videos()
        scene_count = database.count()
        tag_counts = database.list_tags_with_counts()
    finally:
        try:
            database.close()
        except Exception:
            pass

    avg_scenes = scene_count / max(source_count, 1)
    total_gb = stats["total_size_gb"]
    orig_gb = stats["originals_size_gb"]
    scenes_gb = stats["scenes_size_gb"]

    def _fmt_size(gb: float) -> str:
        if gb >= 1.0:
            return f"{gb:.1f} GB"
        return f"{gb * 1024:.0f} MB"

    print(f"\n=== Asset Library Stats ===")
    print(f"Source videos: {source_count}")
    print(f"Scene clips: {scene_count}")
    print(f"Avg scenes per source: {avg_scenes:.1f}")
    print(f"Storage: {_fmt_size(total_gb)} (originals: {_fmt_size(orig_gb)}, scenes: {_fmt_size(scenes_gb)})")
    if tag_counts:
        top_5 = tag_counts[:5]
        tags_str = ", ".join(f"{tag} ({count})" for tag, count in top_5)
        print(f"Top tags: {tags_str}")
    else:
        print("Top tags: (none)")


def _cmd_assets_backfill_captions(args: argparse.Namespace) -> int:
    """Backfill LLM captions for assets that have none."""
    from pathlib import Path
    from google import genai

    from src.assets.captioner import AssetCaptioner
    from src.assets.database import AssetDatabase
    from src.assets.embeddings import EmbeddingService
    from src.assets.ingest import AssetIngestor
    from src.config import settings

    if not getattr(settings, "gemini_api_key", ""):
        print("ERROR: GEMINI_API_KEY is required for caption backfill.")
        return 2

    db = AssetDatabase(settings.database_url)
    db.migrate()
    embedding_service = EmbeddingService()
    client = genai.Client(api_key=settings.gemini_api_key)
    captioner = AssetCaptioner(
        genai_client=client,
        prompt_path="prompts/asset_captioner.md",
        model=getattr(settings, "asset_captioner_model", "gemini-2.5-flash"),
    )

    ingestor = AssetIngestor(
        db=db,
        embedding_service=embedding_service,
        assets_dir=settings.assets_dir,
        captioner=captioner,
    )
    filled = ingestor.backfill_captions(
        limit=args.limit,
        batch_size=args.batch_size,
        dry_run=args.dry_run,
    )
    print(f"Filled {filled} assets; total captioner cost = ${captioner.total_cost_usd:.4f}")
    return 0


def cmd_ingest_file(args: argparse.Namespace) -> None:
    """Ingest a single video file."""
    if args.verbose:
        logging.basicConfig(level=logging.INFO)

    path = Path(args.path)
    if not path.is_file():
        print(f"Error: file not found: {path}", file=sys.stderr)
        sys.exit(1)

    from src.assets.database import AssetDatabase
    from src.assets.embeddings import EmbeddingService
    from src.assets.ingest import AssetIngestor
    from src.config import settings

    database = AssetDatabase(settings.database_url)
    try:
        database.migrate()
        embedding_service = EmbeddingService()
        ingestor = AssetIngestor(
            database, embedding_service, settings.assets_dir,
            captioner=_make_captioner(),
        )

        try:
            result = ingestor.ingest_file(
                path,
                scene_type=args.scene_type,
                tags=args.tags,
                source=args.source,
                scene_threshold=args.threshold,
                max_scene_duration=args.max_scene_duration,
                min_scene_duration=args.min_scene_duration,
            )
        except Exception as exc:
            print(f"Error: {exc}", file=sys.stderr)
            sys.exit(1)

        if result.skipped:
            print(f"Skipped (already ingested): {path.name}")
            print(f"  Source video ID: {result.source_video_id}")
        else:
            print(f"Ingested: {path.name}")
            print(f"  Source video ID: {result.source_video_id}")
            print(f"  Scenes detected: {result.scene_count}")
            if result.asset_ids:
                ids_str = ", ".join(str(a) for a in result.asset_ids)
                print(f"  Asset IDs: {ids_str}")
    finally:
        try:
            database.close()
        except Exception:
            pass


def cmd_backfill_keyframes(args: argparse.Namespace) -> None:
    """Backfill keyframe embeddings for existing assets."""
    if args.verbose:
        logging.basicConfig(level=logging.INFO)

    from src.assets.database import AssetDatabase
    from src.assets.embeddings import EmbeddingService
    from src.assets.ingest import AssetIngestor
    from src.config import settings

    database = AssetDatabase(settings.database_url)
    try:
        database.migrate()
        embedding_service = EmbeddingService()
        ingestor = AssetIngestor(database, embedding_service, settings.assets_dir)
        count = ingestor.backfill_keyframes(
            num_frames=args.num_frames,
        )
        print(f"Backfilled keyframes for {count} assets.")
    finally:
        try:
            database.close()
        except Exception:
            pass


def cmd_backfill_faces(args: argparse.Namespace) -> None:
    """Backfill face detection / character clustering on existing assets."""
    if args.verbose:
        logging.basicConfig(level=logging.INFO)

    from src.assets.database import AssetDatabase
    from src.assets.embeddings import EmbeddingService
    from src.assets.ingest import AssetIngestor
    from src.config import settings

    database = AssetDatabase(settings.database_url)
    try:
        database.migrate()
        embedding_service = EmbeddingService()
        face_detector = _make_face_detector()
        if face_detector is None:
            print(
                "Face detection disabled or unavailable. "
                "Set face_detection_enabled=true and ensure insightface is installed.",
                file=sys.stderr,
            )
            sys.exit(1)
        ingestor = AssetIngestor(
            database, embedding_service, settings.assets_dir,
            face_detector=face_detector,
        )
        result = ingestor.backfill_faces()
        print(
            f"Backfill faces: {result['assets_processed']} assets processed, "
            f"{result['assets_with_faces']} had faces, "
            f"{result['new_characters_created']} new characters created."
        )
    finally:
        try:
            database.close()
        except Exception:
            pass


def cmd_prune_orphaned(args: argparse.Namespace) -> None:
    """Delete DB rows whose on-disk files are missing. Dry-run by default."""
    if args.verbose:
        logging.basicConfig(level=logging.INFO)

    from src.assets.database import AssetDatabase
    from src.assets.paths import resolve_asset_video_path
    from src.config import settings

    database = AssetDatabase(settings.database_url)
    try:
        database.migrate()
        assets_dir = settings.assets_dir

        asset_refs = database.list_all_asset_refs()
        orphan_assets = [
            (row_id, file_path)
            for (row_id, file_path, filename) in asset_refs
            if resolve_asset_video_path(file_path, filename, assets_dir) is None
        ]

        sv_refs = database.list_all_source_video_refs()
        orphan_svs = [
            (row_id, file_path)
            for (row_id, file_path, filename) in sv_refs
            if resolve_asset_video_path(file_path, filename, assets_dir) is None
        ]

        print(
            f"Orphaned assets (scene file missing): "
            f"{len(orphan_assets)} / {len(asset_refs)}"
        )
        for _, p in orphan_assets[:5]:
            print(f"  - {p}")
        if len(orphan_assets) > 5:
            print(f"  ... and {len(orphan_assets) - 5} more")

        print(
            f"Orphaned source_videos (original missing): "
            f"{len(orphan_svs)} / {len(sv_refs)}"
        )
        for _, p in orphan_svs[:5]:
            print(f"  - {p}")
        if len(orphan_svs) > 5:
            print(f"  ... and {len(orphan_svs) - 5} more")

        if not args.execute:
            print("\nDRY RUN (default). Re-run with --execute to delete these rows.")
            return

        deleted_assets = database.delete_assets_bulk([a[0] for a in orphan_assets])
        deleted_svs = database.delete_source_videos_bulk([s[0] for s in orphan_svs])
        print(
            f"\nDeleted: {deleted_assets} asset rows, "
            f"{deleted_svs} source_video rows."
        )
    finally:
        try:
            database.close()
        except Exception:
            pass


def cmd_ingest_directory(args: argparse.Namespace) -> None:
    """Ingest all video files in a directory."""
    if args.verbose:
        logging.basicConfig(level=logging.INFO)

    path = Path(args.path)
    if not path.is_dir():
        print(f"Error: directory not found: {path}", file=sys.stderr)
        sys.exit(1)

    from src.assets.database import AssetDatabase
    from src.assets.embeddings import EmbeddingService
    from src.assets.ingest import AssetIngestor
    from src.config import settings

    database = AssetDatabase(settings.database_url)
    try:
        database.migrate()
        embedding_service = EmbeddingService()
        ingestor = AssetIngestor(
            database, embedding_service, settings.assets_dir,
            captioner=_make_captioner(),
        )

        try:
            results = ingestor.ingest_directory(
                path,
                recursive=args.recursive,
                scene_type=args.scene_type,
                tags=args.tags,
                source=args.source,
                scene_threshold=args.threshold,
                max_scene_duration=args.max_scene_duration,
                min_scene_duration=args.min_scene_duration,
            )
        except Exception as exc:
            print(f"Error: {exc}", file=sys.stderr)
            sys.exit(1)

        total_scenes = sum(r.scene_count for r in results)
        skipped = sum(1 for r in results if r.skipped)
        ingested = len(results) - skipped
        print(f"Ingested {ingested} files ({total_scenes} scenes, {skipped} skipped)")
    finally:
        try:
            database.close()
        except Exception:
            pass


def cmd_ingest_precut(args: argparse.Namespace) -> None:
    """Ingest pre-cut clips (no scene detection)."""
    if args.verbose:
        logging.basicConfig(level=logging.INFO)

    path = Path(args.path)
    if not path.is_dir():
        print(f"Error: directory not found: {path}", file=sys.stderr)
        sys.exit(1)

    from src.assets.database import AssetDatabase
    from src.assets.embeddings import EmbeddingService
    from src.assets.ingest import AssetIngestor
    from src.config import settings

    database = AssetDatabase(settings.database_url)
    try:
        database.migrate()
        embedding_service = EmbeddingService()
        ingestor = AssetIngestor(
            database, embedding_service, settings.assets_dir,
            captioner=_make_captioner(),
        )

        try:
            asset_ids = ingestor.ingest_precut_clips(
                path,
                source=args.source,
                tags=args.tags,
                max_scene_duration=args.max_scene_duration,
                min_scene_duration=args.min_scene_duration,
            )
        except Exception as exc:
            print(f"Error: {exc}", file=sys.stderr)
            sys.exit(1)

        print(f"Ingested {len(asset_ids)} pre-cut clips from {path}")
    finally:
        try:
            database.close()
        except Exception:
            pass


def cmd_ingest_reingest(args: argparse.Namespace) -> None:
    """Re-ingest a source video with a new scene detection threshold."""
    if args.verbose:
        logging.basicConfig(level=logging.INFO)

    import uuid as uuid_mod
    try:
        source_id = uuid_mod.UUID(args.source_video_id)
    except ValueError:
        print(f"Error: Invalid UUID: {args.source_video_id}", file=sys.stderr)
        sys.exit(1)

    from src.assets.database import AssetDatabase
    from src.assets.embeddings import EmbeddingService
    from src.assets.ingest import AssetIngestor
    from src.config import settings

    database = AssetDatabase(settings.database_url)
    try:
        database.migrate()
        embedding_service = EmbeddingService()
        ingestor = AssetIngestor(
            database, embedding_service, settings.assets_dir,
            captioner=_make_captioner(),
        )

        try:
            result = ingestor.reingest_source(
                source_id,
                scene_threshold=args.threshold,
            )
        except Exception as exc:
            print(f"Error: {exc}", file=sys.stderr)
            sys.exit(1)

        print(f"Re-ingested: source {result.source_video_id}")
        print(f"  Scenes detected: {result.scene_count}")
        if result.asset_ids:
            ids_str = ", ".join(str(a) for a in result.asset_ids)
            print(f"  Asset IDs: {ids_str}")
    finally:
        try:
            database.close()
        except Exception:
            pass


def cmd_tags_add(args: argparse.Namespace) -> None:
    """Add tags to assets matching a source video or filename pattern."""
    if args.verbose:
        logging.basicConfig(level=logging.INFO)

    if not args.source_video and not args.filename_like:
        print("Error: provide --source-video or --filename-like", file=sys.stderr)
        sys.exit(1)

    from src.assets.database import AssetDatabase
    from src.config import settings

    database = AssetDatabase(settings.database_url)
    try:
        database.migrate()
        if args.source_video:
            import uuid as uuid_mod
            try:
                source_id = uuid_mod.UUID(args.source_video)
            except ValueError:
                print(f"Error: Invalid UUID: {args.source_video}", file=sys.stderr)
                sys.exit(1)
            count = database.add_tags_by_source(source_id, args.tags)
        else:
            # Find assets by filename pattern and add tags
            with database._conn() as conn:
                cur = conn.cursor()
                cur.execute(
                    "UPDATE assets "
                    "SET tags = ARRAY(SELECT DISTINCT unnest(tags || %s::text[])) "
                    "WHERE filename LIKE %s;",
                    (args.tags, args.filename_like),
                )
                count = cur.rowcount
        print(f"Added tags {args.tags} to {count} asset(s)")
    finally:
        try:
            database.close()
        except Exception:
            pass


# ---------------------------------------------------------------------------
# Drive command handlers
# ---------------------------------------------------------------------------


def _get_drive_connector():
    """Create a DriveConnector with current config and database."""
    from src.assets.database import AssetDatabase
    from src.assets.drive import DriveConnector
    from src.config import settings

    database = AssetDatabase(settings.database_url)
    database.migrate()
    connector = DriveConnector(config=settings, db=database)
    return connector, database


def _make_face_detector():
    """Construct FaceDetector when enabled, else None. Mirrors pipeline_runner."""
    from src.config import settings as _settings

    if not getattr(_settings, "face_detection_enabled", False):
        return None
    try:
        from src.assets.face_detector import FaceDetector, InsightFaceBackend
        return FaceDetector(backend=InsightFaceBackend())
    except Exception:
        import logging as _logging
        _logging.getLogger(__name__).exception(
            "FaceDetector init failed — continuing without face detection"
        )
        return None


def _make_captioner():
    """Construct AssetCaptioner when caption retrieval is enabled, else None."""
    from src.config import settings as _settings

    if not getattr(_settings, "enable_caption_retrieval", False):
        return None
    api_key = getattr(_settings, "gemini_api_key", "")
    if not api_key:
        return None
    try:
        from src.assets.captioner import AssetCaptioner
        from google import genai
        client = genai.Client(api_key=api_key)
        return AssetCaptioner(
            genai_client=client,
            prompt_path="prompts/asset_captioner.md",
            model=getattr(_settings, "asset_captioner_model", "gemini-2.5-flash"),
        )
    except Exception:
        import logging as _logging
        _logging.getLogger(__name__).exception(
            "AssetCaptioner init failed — continuing without caption generation"
        )
        return None


def cmd_drive_auth() -> None:
    """Authenticate with Google Drive via OAuth2."""
    connector, database = _get_drive_connector()
    try:
        connector.authenticate()
        about = connector.service.about().get(fields="user").execute()
        email = about.get("user", {}).get("emailAddress", "unknown")
        print(f"Connected as {email}")
    except Exception as exc:
        print(f"Error: {exc}", file=sys.stderr)
        sys.exit(1)
    finally:
        try:
            database.close()
        except Exception:
            pass


def cmd_drive_ls(args: argparse.Namespace) -> None:
    """List videos in a Drive folder."""
    connector, database = _get_drive_connector()
    try:
        connector.authenticate()
        videos = connector.list_videos(folder_id=args.folder, recursive=args.recursive)
        if not videos:
            print("No videos found.")
            return
        print(f"{'Name':<40} {'Size':>10} {'Folder':<30} {'Ingested?':>10}")
        print("-" * 95)
        for v in videos:
            size_mb = v.size_bytes / 1024**2
            status = "Yes" if v.already_ingested else "No"
            print(f"{v.name:<40} {size_mb:>8.1f}MB {v.folder_path:<30} {status:>10}")
        print(f"\nTotal: {len(videos)} videos")
    except Exception as exc:
        print(f"Error: {exc}", file=sys.stderr)
        sys.exit(1)
    finally:
        try:
            database.close()
        except Exception:
            pass


def cmd_drive_folders(args: argparse.Namespace) -> None:
    """List subfolders in a Drive folder."""
    connector, database = _get_drive_connector()
    try:
        connector.authenticate()
        folders = connector.list_folders(parent_folder_id=args.folder)
        if not folders:
            print("No subfolders found.")
            return
        print(f"{'Name':<30} {'Path':<40} {'Videos':>8} {'Subfolders':>12}")
        print("-" * 95)
        for f in folders:
            print(f"{f.name:<30} {f.path:<40} {f.video_count:>8} {f.subfolder_count:>12}")
    except Exception as exc:
        print(f"Error: {exc}", file=sys.stderr)
        sys.exit(1)
    finally:
        try:
            database.close()
        except Exception:
            pass


def cmd_drive_ingest(args: argparse.Namespace) -> None:
    """Ingest a single video from Google Drive."""
    if args.verbose:
        logging.basicConfig(level=logging.INFO)
    from src.assets.embeddings import EmbeddingService
    from src.assets.ingest import AssetIngestor
    from src.config import settings

    connector, database = _get_drive_connector()
    try:
        connector.authenticate()
        embedding_service = EmbeddingService()
        ingestor = AssetIngestor(
            db=connector.db, embedding_service=embedding_service,
            assets_dir=settings.assets_dir, drive_connector=connector,
            face_detector=_make_face_detector(),
            captioner=_make_captioner(),
        )
        result = ingestor.ingest_from_drive(
            args.file, scene_type=args.scene_type, tags=args.tags,
            source=args.source, scene_threshold=args.threshold,
            max_scene_duration=args.max_scene_duration,
            min_scene_duration=args.min_scene_duration, force=args.force,
        )
        if result.skipped:
            print(f"Skipped (already ingested): {args.file}")
            print(f"  Source video ID: {result.source_video_id}")
        else:
            print(f"Ingested from Drive: {args.file}")
            print(f"  Source video ID: {result.source_video_id}")
            print(f"  Scenes detected: {result.scene_count}")
    except Exception as exc:
        print(f"Error: {exc}", file=sys.stderr)
        sys.exit(1)
    finally:
        try:
            database.close()
        except Exception:
            pass


def cmd_drive_ingest_folder(args: argparse.Namespace) -> None:
    """Ingest all new videos from a Drive folder."""
    if args.verbose:
        logging.basicConfig(level=logging.INFO)
    from src.assets.embeddings import EmbeddingService
    from src.assets.ingest import AssetIngestor
    from src.config import settings

    connector, database = _get_drive_connector()
    try:
        connector.authenticate()
        embedding_service = EmbeddingService()
        ingestor = AssetIngestor(
            db=connector.db, embedding_service=embedding_service,
            assets_dir=settings.assets_dir, drive_connector=connector,
            face_detector=_make_face_detector(),
            captioner=_make_captioner(),
        )
        results = ingestor.ingest_drive_folder(
            folder_id=args.folder, recursive=args.recursive,
            scene_type=args.scene_type, tags=args.tags, source=args.source,
            scene_threshold=args.threshold,
            max_scene_duration=args.max_scene_duration,
            min_scene_duration=args.min_scene_duration,
        )
        ingested = sum(1 for r in results if not r.skipped)
        total_scenes = sum(r.scene_count for r in results)
        skipped = sum(1 for r in results if r.skipped)
        print(f"Ingested {ingested} files ({total_scenes} scenes, {skipped} skipped)")
    except Exception as exc:
        print(f"Error: {exc}", file=sys.stderr)
        sys.exit(1)
    finally:
        try:
            database.close()
        except Exception:
            pass


def cmd_drive_reingest(args: argparse.Namespace) -> None:
    """Re-ingest a Drive-sourced video with a new threshold."""
    if args.verbose:
        logging.basicConfig(level=logging.INFO)
    import uuid as uuid_mod
    try:
        source_id = uuid_mod.UUID(args.source_id)
    except ValueError:
        print(f"Error: Invalid UUID: {args.source_id}", file=sys.stderr)
        sys.exit(1)
    from src.assets.embeddings import EmbeddingService
    from src.assets.ingest import AssetIngestor
    from src.config import settings

    connector, database = _get_drive_connector()
    try:
        connector.authenticate()
        embedding_service = EmbeddingService()
        ingestor = AssetIngestor(
            db=connector.db, embedding_service=embedding_service,
            assets_dir=settings.assets_dir, drive_connector=connector,
            captioner=_make_captioner(),
        )
        result = ingestor.reingest_from_drive(source_id, scene_threshold=args.threshold)
        print(f"Re-ingested from Drive: source {result.source_video_id}")
        print(f"  Scenes detected: {result.scene_count}")
    except Exception as exc:
        print(f"Error: {exc}", file=sys.stderr)
        sys.exit(1)
    finally:
        try:
            database.close()
        except Exception:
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
    elif args.command == "generate":
        cmd_generate(args)
    elif args.command == "backfill-keyframes":
        cmd_backfill_keyframes(args)
    elif args.command == "backfill-faces":
        cmd_backfill_faces(args)
    elif args.command == "prune-orphaned":
        cmd_prune_orphaned(args)
    elif args.command == "assets":
        if args.assets_command == "stats":
            cmd_assets_stats()
        elif args.assets_command == "generations":
            cmd_assets_generations(args)
        elif args.assets_command == "ingest":
            if args.ingest_command == "file":
                cmd_ingest_file(args)
            elif args.ingest_command == "directory":
                cmd_ingest_directory(args)
            elif args.ingest_command == "precut":
                cmd_ingest_precut(args)
            elif args.ingest_command == "reingest":
                cmd_ingest_reingest(args)
        elif args.assets_command == "backfill-captions":
            _cmd_assets_backfill_captions(args)
        elif args.assets_command == "tags":
            if args.tags_command == "add":
                cmd_tags_add(args)
    elif args.command == "drive":
        if args.drive_command == "auth":
            cmd_drive_auth()
        elif args.drive_command == "ls":
            cmd_drive_ls(args)
        elif args.drive_command == "folders":
            cmd_drive_folders(args)
        elif args.drive_command == "ingest":
            cmd_drive_ingest(args)
        elif args.drive_command == "ingest-folder":
            cmd_drive_ingest_folder(args)
        elif args.drive_command == "reingest":
            cmd_drive_reingest(args)


if __name__ == "__main__":
    main()
