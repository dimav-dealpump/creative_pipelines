"""Implementation of the `smm render` subcommand."""
from __future__ import annotations

import argparse
import hashlib
import random
import sys
from pathlib import Path

from smm.brief import BriefValidationError, load_brief, validate_brief
from smm.compositor.ffmpeg_graph import compose, brief_to_state_specs
from smm.heygen.srt import parse_srt
from smm.overlays.compose_state import render_back_state, render_front_state
from smm.pantone import load_palette
from smm.paths import MATTED_MOV, OVERLAYS_DIR, CUTOUTS_DIR
from smm.source_prep.matte import MatteError, matte_speaker

CANVAS_W, CANVAS_H = 1080, 1920
FPS = 25


def _stable_seed(spec, n_cutouts: int) -> int:
    """Return a stable 32-bit seed derived from state identity.

    Uses MD5 (not Python's hash()) to ensure cross-process reproducibility
    regardless of PYTHONHASHSEED.

    Length-prefixed encoding makes the hash collision-safe: field values
    containing the old ``|`` separator can no longer produce identical keys.
    E.g. ("red|black", "white") vs ("red", "black|white") are distinct.
    """
    parts = (spec.base, spec.contrast, spec.adj, str(n_cutouts))
    h = hashlib.md5(usedforsecurity=False)
    for p in parts:
        b = p.encode("utf-8")
        h.update(len(b).to_bytes(4, "big"))
        h.update(b)
    return int.from_bytes(h.digest()[:4], "big")


def render_cmd(args: argparse.Namespace) -> int:
    """Entry point invoked from cli.py for the `render` subcommand."""
    try:
        brief = load_brief(args.brief)
    except FileNotFoundError as e:
        print(f"ERROR: {e}", file=sys.stderr)
        return 2

    palette = load_palette()
    cues = parse_srt(brief.source.artifacts.srt_path)

    try:
        validate_brief(brief, palette=palette, srt_cues=cues)
    except BriefValidationError as e:
        print(f"ERROR: brief invalid: {e}", file=sys.stderr)
        return 2

    src_video = Path(brief.source.artifacts.video_path)

    # 1. Ensure speaker matte
    try:
        matte_speaker(src=src_video, out=MATTED_MOV, force=args.rebuild_matte)
    except MatteError as e:
        print(f"ERROR: matte failed: {e}", file=sys.stderr)
        return 3

    # 2. Render back/front overlay PNGs per state
    OVERLAYS_DIR.mkdir(parents=True, exist_ok=True)
    state_specs = brief_to_state_specs(brief, cues)

    # Cutouts: deterministic pick (sorted, one per state, repeating if fewer than n*4)
    cutouts = sorted(p for p in CUTOUTS_DIR.glob("*.png") if not p.stem.startswith("_"))
    if len(cutouts) < 4:
        print(f"ERROR: need at least 4 cutouts in {CUTOUTS_DIR}; got {len(cutouts)}",
              file=sys.stderr)
        return 4

    # Cutout selection — deterministic.
    # Default: per-state seed derived from (base, contrast, adj, len(cutouts)).
    # This means each state's sample is independent — adding/removing files in
    # CUTOUTS_DIR or rendering only some states won't shift others.
    # Legacy: shared Random(42) consumed sequentially. Reproduces the original
    # POC behavior; preserved for byte-equivalence with assets/composite_color_combos_v2.mp4.
    legacy_rng_state: random.Random | None = random.Random(42) if args.legacy_rng else None

    back_paths: list[Path] = []
    front_paths: list[Path] = []
    for i, spec in enumerate(state_specs):
        back_p = OVERLAYS_DIR / f"state_{i:02d}_back.png"
        front_p = OVERLAYS_DIR / f"state_{i:02d}_front.png"
        if args.rebuild_overlays or not back_p.exists():
            render_back_state(spec, palette=palette,
                              canvas_size=(CANVAS_W, CANVAS_H)).save(back_p)
        if args.rebuild_overlays or not front_p.exists():
            if spec.kind == "outro":
                seg_models = []
            elif legacy_rng_state is not None:
                seg_models = legacy_rng_state.sample(cutouts, k=4)
            else:
                per_state_rng = random.Random(_stable_seed(spec, len(cutouts)))
                seg_models = per_state_rng.sample(cutouts, k=4)
            if spec.kind == "outro" and brief.outro is not None:
                cta_title = brief.outro.text
                cta_subtitle = brief.outro.cta_subtitle
            else:
                cta_title = cta_subtitle = None
            render_front_state(
                spec, cutouts=seg_models, palette=palette,
                canvas_size=(CANVAS_W, CANVAS_H),
                slot_w=brief.compositor.model_row.slot_w,
                slot_h=brief.compositor.model_row.slot_h,
                overlap=brief.compositor.model_row.overlap,
                y_offset=brief.compositor.model_row.y_offset,
                cta_title=cta_title,
                cta_subtitle=cta_subtitle,
            ).save(front_p)
        back_paths.append(back_p)
        front_paths.append(front_p)

    # 3. Compose
    out = Path(args.out)
    compose(
        brief=brief, srt_cues=cues,
        matted_speaker=MATTED_MOV,
        back_overlays=back_paths, front_overlays=front_paths,
        out=out, fps=FPS,
        transition_s=brief.compositor.transition_s,
    )
    print(f"DONE: {out}")
    return 0
