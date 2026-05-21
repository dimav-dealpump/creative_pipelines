"""CLI handler for `smm format2 <name> <photo>` (or `--inputs YAML`).

WS5: replaces the WS1 validate-only stub with a real orchestrator dispatch.
"""
from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

from smm.format2.brief import (
    CelebrityConfig,
    Format2Brief,
    Format2BriefError,
    load_brief,
    validate_brief,
)
from smm.format2.matte_cache import template_sha
from smm.format2.orchestrator import Format2Error, reel
from smm.paths import FORMAT2_MATTE_CACHE_DIR

_log = logging.getLogger("smm.format2.cli")

# Convention path for the pre-baked format-1 CTA tail. Positional-mode runs
# (`smm format2 <name> <photo>`) auto-populate compositor.cta_clip_path with
# this file when (a) the user didn't pass --cta-clip / --no-cta, and (b) the
# file exists. The path is repo-root-relative; the CLI resolves it before the
# existence check so it works from any CWD.
DEFAULT_CTA_CLIP_PATH = "assets/smm/format2_cta.mp4"


def add_subparser(subparsers: argparse._SubParsersAction) -> argparse.ArgumentParser:
    """Register the `format2` subcommand on the given subparsers action."""
    p = subparsers.add_parser(
        "format2",
        help="Render a per-celebrity seasonal-portrait reel",
        description=(
            "Format-2 reel: 2x2 seasonal collage hook + 4 portrait reveals + "
            "CTA, composited on top of reel_format_2_speaker_template.mp4."
        ),
    )
    p.add_argument("name", nargs="?", help="Celebrity name (positional; mutually exclusive with --inputs)")
    p.add_argument("photo", nargs="?", help="Path to reference photo (positional)")
    p.add_argument("--inputs", help="Path to inputs.yaml (mutually exclusive with positional)")
    p.add_argument("-o", "--out", required=True, help="Output reel.mp4 path")
    p.add_argument("--run-dir", default=None, help="Per-run artifact dir")
    p.add_argument("--no-cache", action="store_true",
                   help="Re-run every stage even if artifacts exist")
    p.add_argument("--rebuild-matte", action="store_true",
                   help="Delete cached matte before run (forces stage C re-run)")
    p.add_argument("--look-id", default=None, help="HeyGen look_id override")
    p.add_argument("--voice-id", default=None, help="HeyGen voice_id override")
    p.add_argument("--heygen-speed", type=float, default=None,
                   help="HeyGen speech-rate multiplier (1.0 = no change)")
    p.add_argument("--burn-captions", choices=("on", "off"), default=None,
                   help="Burn TikTok-style captions on cues 4-7 (default: on)")
    # CTA tail controls (2026-05-21). For positional-mode runs we auto-pick
    # DEFAULT_CTA_CLIP_PATH if present so `smm format2 <name> <photo>` matches
    # the JL reel shape with zero brief authoring. --inputs mode is untouched
    # — the brief author decides via compositor.cta_clip_path.
    cta_grp = p.add_mutually_exclusive_group()
    cta_grp.add_argument("--cta-clip", default=None,
                         help=("Override CTA clip path. Positional mode also "
                               "auto-defaults to assets/smm/format2_cta.mp4 "
                               "when this is unset and the file exists."))
    cta_grp.add_argument("--no-cta", action="store_true",
                         help="Disable CTA append even if a default would apply")
    p.add_argument("--speed", type=float, default=None,
                   help=("Global post-compose speedup, in [1.0, 2.0]. "
                         "Overrides brief.compositor.speed (default 1.25). "
                         "atempo preserves pitch; bounds enforced by validate_brief."))
    return p


def format2_cmd(args: argparse.Namespace) -> int:
    """Dispatched from smm.cli.main when args.cmd == 'format2'.

    Returns:
        0 on success, 1 on Format2*Error, 2 on argparse misuse.
    """
    # Mutual exclusion of positional args and --inputs (preserved from WS1).
    has_positional = bool(args.name) or bool(args.photo)
    if args.inputs and has_positional:
        print("error: --inputs is mutually exclusive with positional <name> <photo>",
              file=sys.stderr)
        return 2
    if args.inputs is None and not (args.name and args.photo):
        print("error: provide both <name> and <photo> positionally, or use --inputs <yaml>",
              file=sys.stderr)
        return 2

    # Build brief.
    try:
        if args.inputs:
            brief = load_brief(Path(args.inputs))
        else:
            brief = Format2Brief(
                schema_version=1,
                celebrity=CelebrityConfig(name=args.name, photo=args.photo),
            )
    except Format2BriefError as e:
        print(f"brief load failed: {e}", file=sys.stderr)
        return 1

    # Apply CLI overrides.
    if args.look_id is not None:
        brief.heygen.look_id = args.look_id
    if args.voice_id is not None:
        brief.heygen.voice_id = args.voice_id
    if args.heygen_speed is not None:
        brief.heygen.speed = args.heygen_speed
    if args.burn_captions is not None:
        brief.compositor.burned_captions.enabled = (args.burn_captions == "on")
    if args.run_dir is not None:
        brief.run_dir = args.run_dir

    # CTA precedence (later wins): brief field <  positional convenience
    # default  <  --cta-clip / --no-cta. --inputs mode skips the convenience
    # default — the brief author already decided.
    if args.no_cta:
        brief.compositor.cta_clip_path = None
    elif args.cta_clip is not None:
        brief.compositor.cta_clip_path = args.cta_clip
    elif not args.inputs and brief.compositor.cta_clip_path is None:
        if Path(DEFAULT_CTA_CLIP_PATH).is_file():
            brief.compositor.cta_clip_path = DEFAULT_CTA_CLIP_PATH

    # --speed wins over brief.compositor.speed. validate_brief bounds-checks.
    if args.speed is not None:
        brief.compositor.speed = args.speed

    # Validate. require_matte=False unconditionally: the matte is a generated
    # artifact (orchestrator stage C, matte_template — always invoked, sha-keyed
    # cache); it is never a required input and brief.template.matte_path is
    # never written by the pipeline. --rebuild-matte still forces a cache rebuild
    # via the deletion below; it is not a workaround for a missing-matte check.
    try:
        validate_brief(brief, require_matte=False)
    except Format2BriefError as e:
        print(f"brief validation failed: {e}", file=sys.stderr)
        return 1

    # --rebuild-matte: delete the sha-keyed cache entry so stage C forces a rebuild.
    if args.rebuild_matte:
        try:
            sha = template_sha(Path(brief.template.video_path))
            cached = FORMAT2_MATTE_CACHE_DIR / f"{sha[:12]}.mov"
            if cached.exists():
                cached.unlink()
                _log.info("--rebuild-matte: removed cached %s", cached)
        except OSError as e:
            print(f"--rebuild-matte: failed to clear cache: {e}", file=sys.stderr)
            return 1

    # Dispatch.
    out_path = Path(args.out)
    run_dir = Path(args.run_dir) if args.run_dir else None
    try:
        result = reel(brief, out_path, run_dir=run_dir, no_cache=args.no_cache)
    except Format2Error as e:
        print(f"format2 {e.stage} stage failed in {e.run_dir}: {e.cause}",
              file=sys.stderr)
        return 1

    print(f"format2: rendered {result}")
    return 0
