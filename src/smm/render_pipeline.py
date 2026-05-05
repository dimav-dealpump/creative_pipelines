"""Brief → reel.mp4 rendering pipeline.

Pure function form of the legacy `cli_render.render_cmd`. The CLI handler
is now a thin wrapper that converts argparse Namespace → these kwargs and
maps exceptions to exit codes; the orchestrator (sub-spec 07) calls this
function directly without going through argparse.
"""
from __future__ import annotations

import hashlib
import random
from pathlib import Path
from typing import Callable

from smm.brief import BriefValidationError, load_brief, validate_brief
from smm.compositor.ffmpeg_graph import brief_to_state_specs, compose
from smm.heygen.srt import parse_srt
from smm.overlays.compose_state import render_back_state, render_front_state
from smm.pantone import load_palette
from smm.paths import CUTOUTS_DIR, MATTED_MOV, OVERLAYS_DIR
from smm.recolor import recolor_for_segment
from smm.source_prep.matte import matte_speaker

RecolorFn = Callable[[str, str, int], list[Path]]
"""Type alias: (base, contrast, n) → list of recolored cutout PNG paths.

Production default: ``smm.recolor.recolor_for_segment``. Tests inject a stub
returning fixture paths so render_brief unit tests don't hit Gemini or RVM.
"""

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


def _caption_y_for_row(*, canvas_h: int, slot_h: int, y_offset: int) -> int:
    """Spec-06 caption_y rule: caption sits 220 px above the model row top.

    Formula: max(0, canvas_h - slot_h - y_offset - 220).
    """
    return max(0, canvas_h - slot_h - y_offset - 220)


def render_brief(
    brief_path: Path,
    out_path: Path,
    *,
    rebuild_matte: bool = False,
    rebuild_overlays: bool = False,
    legacy_rng: bool = False,
    recolor_fn: RecolorFn | None = None,
) -> Path:
    """Render `brief_path` → `out_path`.

    Pure rendering — no LLM calls, no HeyGen calls. Caller is responsible for
    ensuring `brief_path` exists and the brief's `source.artifacts.video_path`
    points at a real MP4.

    Raises:
        FileNotFoundError: brief_path doesn't exist.
        BriefValidationError: brief fails palette/cue validation.
        RuntimeError: cutouts directory has fewer than 4 PNGs, matte/compose fail.
        RecolorError: recolor_fn (default: recolor_for_segment) raised — see
            smm.recolor for the failure surface (Gemini / RVM / pool size).
    """
    brief_path = Path(brief_path)
    out_path = Path(out_path)
    if not brief_path.is_file():
        raise FileNotFoundError(f"brief not found: {brief_path}")

    brief = load_brief(brief_path)
    palette = load_palette()
    cues = parse_srt(brief.source.artifacts.srt_path)

    try:
        validate_brief(brief, palette=palette, srt_cues=cues)
    except BriefValidationError as e:
        raise RuntimeError(f"brief invalid: {e}") from e

    src_video = Path(brief.source.artifacts.video_path)

    matte_speaker(src=src_video, out=MATTED_MOV, force=rebuild_matte)

    OVERLAYS_DIR.mkdir(parents=True, exist_ok=True)
    state_specs = brief_to_state_specs(brief, cues)

    cutouts = sorted(p for p in CUTOUTS_DIR.glob("*.png") if not p.stem.startswith("_"))
    if len(cutouts) < 4:
        raise RuntimeError(
            f"need at least 4 cutouts in {CUTOUTS_DIR}; got {len(cutouts)}"
        )

    legacy_rng_state: random.Random | None = random.Random(42) if legacy_rng else None
    active_recolor_fn: RecolorFn = recolor_fn if recolor_fn is not None else recolor_for_segment

    back_paths: list[Path] = []
    front_paths: list[Path] = []
    for i, spec in enumerate(state_specs):
        back_p = OVERLAYS_DIR / f"state_{i:02d}_back.png"
        front_p = OVERLAYS_DIR / f"state_{i:02d}_front.png"
        if rebuild_overlays or not back_p.exists():
            render_back_state(
                spec, palette=palette, canvas_size=(CANVAS_W, CANVAS_H),
            ).save(back_p)
        if rebuild_overlays or not front_p.exists():
            if spec.kind == "outro":
                seg_models = []
            elif legacy_rng_state is not None:
                seg_models = legacy_rng_state.sample(cutouts, k=4)
            else:
                seg_models = active_recolor_fn(spec.base, spec.contrast, 4)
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
                caption_y=_caption_y_for_row(
                    canvas_h=CANVAS_H,
                    slot_h=brief.compositor.model_row.slot_h,
                    y_offset=brief.compositor.model_row.y_offset,
                ),
                cta_title=cta_title,
                cta_subtitle=cta_subtitle,
            ).save(front_p)
        back_paths.append(back_p)
        front_paths.append(front_p)

    compose(
        brief=brief, srt_cues=cues,
        matted_speaker=MATTED_MOV,
        back_overlays=back_paths, front_overlays=front_paths,
        out=out_path, fps=FPS,
        transition_s=brief.compositor.transition_s,
    )
    return out_path
