"""`smm reel` subcommand. Thin argparse wrapper around orchestrator.reel."""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

from smm.compositor.ffmpeg_graph import CompositorError
from smm.orchestrator import OrchestratorError, reel
from smm.recolor import RecolorError


def reel_cmd(args: argparse.Namespace) -> int:
    script_path = Path(args.script)
    if not script_path.is_file():
        print(f"error: script not found: {script_path}", file=sys.stderr)
        return 2
    run_dir = Path(args.run_dir) if args.run_dir else None
    try:
        reel(
            script_path=script_path,
            out_path=Path(args.out),
            avatar_id=args.avatar,
            voice_id=args.voice,
            run_dir=run_dir,
            skip_silence_trim=args.skip_silence_trim,
            no_cache=args.no_cache,
            speed=args.speed,
            audio_speedup=args.audio_speedup,
            clothes_clip_path=getattr(args, "clothes_clip", None),
            quiz_clip_path=getattr(args, "quiz_clip", None),
            transition_style=getattr(args, "transition_style", "slides"),
            sfx_enabled=not getattr(args, "no_sfx", False),
            speedup=getattr(args, "speedup", 1.0),
        )
    except OrchestratorError as e:
        print(f"error: {e}", file=sys.stderr)
        # Preserve the typed-error contract that smm render exposes:
        # RecolorError → 5, CompositorError → 6. Without this the orchestrator
        # collapses everything to 1 and callers can't distinguish failure modes.
        if isinstance(e.cause, RecolorError):
            return 5
        if isinstance(e.cause, CompositorError):
            return 6
        return 1
    return 0
