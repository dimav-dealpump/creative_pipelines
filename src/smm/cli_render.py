"""Implementation of the `smm render` subcommand. Thin wrapper around
`render_pipeline.render_brief`."""
from __future__ import annotations

import argparse
import sys

from smm.brief import BriefValidationError
from smm.compositor.ffmpeg_graph import CompositorError
from smm.recolor import RecolorError
from smm.render_pipeline import render_brief
from smm.source_prep.matte import MatteError


def render_cmd(args: argparse.Namespace) -> int:
    try:
        out = render_brief(
            args.brief, args.out,
            rebuild_matte=args.rebuild_matte,
            rebuild_overlays=args.rebuild_overlays,
            legacy_rng=args.legacy_rng,
            speedup_override=args.speedup,
        )
    except FileNotFoundError as e:
        print(f"ERROR: {e}", file=sys.stderr)
        return 2
    except BriefValidationError as e:
        print(f"ERROR: brief invalid: {e}", file=sys.stderr)
        return 2
    except MatteError as e:
        print(f"ERROR: matte failed: {e}", file=sys.stderr)
        return 3
    except RecolorError as e:
        print(f"ERROR: recolor failed: {e}", file=sys.stderr)
        return 5
    except CompositorError as e:
        print(f"ERROR: compositor failed: {e}", file=sys.stderr)
        return 6
    except RuntimeError as e:
        # Includes the "need at least 4 cutouts" path from render_brief
        msg = str(e)
        if "cutouts" in msg:
            print(f"ERROR: {msg}", file=sys.stderr)
            return 4
        if "brief invalid" in msg:
            print(f"ERROR: {msg}", file=sys.stderr)
            return 2
        print(f"ERROR: {msg}", file=sys.stderr)
        return 1
    print(f"DONE: {out}")
    return 0
