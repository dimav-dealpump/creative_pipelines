"""`smm reel` subcommand. Thin argparse wrapper around orchestrator.reel."""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

from smm.orchestrator import OrchestratorError, reel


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
        )
    except OrchestratorError as e:
        print(f"error: {e}", file=sys.stderr)
        return 1
    return 0
