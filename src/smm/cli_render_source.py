"""`smm render-source` subcommand: HeyGen render + optional silence trim only.

Useful for iterating on script wording without burning extraction or compose
cycles. Output goes to the run_dir; the caller can later invoke `smm extract`
+ `smm render` (or `smm reel` with the same run_dir to reuse the artifacts).
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

from smm.heygen.client import render as _heygen_render
from smm.heygen.defaults import (
    DEFAULT_ASPECT_RATIO,
    DEFAULT_AVATAR_ID,
    DEFAULT_VOICE_ID,
)
from smm.source_prep.silence_trim import TrimError, trim_silence as _trim_silence


def render_source_cmd(args: argparse.Namespace) -> int:
    script_path = Path(args.script)
    if not script_path.is_file():
        print(f"error: script not found: {script_path}", file=sys.stderr)
        return 2
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    avatar = args.avatar or DEFAULT_AVATAR_ID
    voice = args.voice or DEFAULT_VOICE_ID
    if not avatar or not voice:
        print("error: --avatar and --voice are required (no defaults configured)",
              file=sys.stderr)
        return 2

    script = script_path.read_text(encoding="utf-8")
    try:
        artifacts = _heygen_render(
            script, avatar, voice, out_dir, aspect_ratio=DEFAULT_ASPECT_RATIO,
        )
    except RuntimeError as e:
        print(f"error: HeyGen render failed: {e}", file=sys.stderr)
        return 3

    if args.skip_silence_trim:
        print(f"DONE: {artifacts.video_path} (silence trim skipped)")
        return 0

    try:
        result = _trim_silence(
            artifacts.video_path, artifacts.srt_path,
            out_dir / "trimmed.mp4", out_dir / "trimmed.srt",
        )
    except TrimError as e:
        print(f"error: silence trim failed: {e}", file=sys.stderr)
        return 4
    print(f"DONE: {result.out_video} (trimmed {result.removed_total_s:.2f}s)")
    return 0
