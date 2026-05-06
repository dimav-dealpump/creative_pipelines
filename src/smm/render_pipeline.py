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

from smm.brief import BriefValidationError, ModelRowConfig, load_brief, validate_brief
from smm.compositor.ffmpeg_graph import brief_to_state_specs, compose
from smm.heygen.srt import parse_srt
from smm.overlays.compose_state import StateSpec, render_back_state, render_front_state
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


def _caption_y_for_row(*, canvas_h: int, slot_h: int, y_offset: int) -> int:
    """Spec-06 caption_y rule: caption sits 220 px above the model row top.

    Formula: max(0, canvas_h - slot_h - y_offset - 220).
    """
    return max(0, canvas_h - slot_h - y_offset - 220)


def _spec_cache_key(
    spec: StateSpec,
    *,
    model_row: ModelRowConfig,
    legacy_rng: bool,
    outro_text: str | None = None,
    outro_cta_subtitle: str | None = None,
) -> str:
    """8-hex-char digest of every brief field that the overlay PNG bakes in.

    Editing any of these must invalidate the corresponding overlay PNG so the
    re-render picks up the new value. Keying by state index alone (the
    pre-fix behavior) silently composited stale overlays onto fresh briefs.

    Hashed fields:
      - spec identity: (kind, base, contrast, adj)
      - row geometry: (slot_w, slot_h, overlap, y_offset)
      - cutout selector mode: legacy_rng — legacy path uses Random(42).sample
        and the non-legacy path uses recolor_for_segment; same spec, different
        cutouts, must yield different cache keys
      - outro copy: (outro.text, outro.cta_subtitle) — baked into the front PNG
        for outro states; ignored for non-outro states (caller passes None)

    8 hex chars = 32 bits → birthday-bound collision probability at ~2k briefs
    is ~10^-6, fine for a non-security cache key.

    NOTE: this digest is also reused as the seed for `_sample_models_for_state`
    (FB3). Any change to digest length, hash algorithm, or hashed-field set
    shifts every cast assignment in production. The pinned-output test
    `test_sample_models_pinned_output_for_known_spec` is the regression guard
    — if it fails after a change here, that's the signal to verify the cast
    drift is intentional.
    """
    h = hashlib.md5(usedforsecurity=False)
    payload = "|".join([
        spec.kind,
        spec.base or "",
        spec.contrast or "",
        spec.adj or "",
        f"row={model_row.slot_w}x{model_row.slot_h}o{model_row.overlap}y{model_row.y_offset}",
        f"legacy_rng={int(legacy_rng)}",
        f"outro_text={outro_text or ''}",
        f"outro_cta={outro_cta_subtitle or ''}",
    ])
    h.update(payload.encode("utf-8"))
    return h.hexdigest()[:8]


_CAST_SIZE = 4
"""Number of recolored cutouts shown in the model row per state.

The compositor's row-layout assumption (`render_models_row` in
`overlays.compose_state`) is `n` slots whatever `n` is; today every brief
emits four. If row width or arrangement ever supports a variable cast, lift
this into `Brief.compositor` alongside `model_pool_size`.
"""


def _sample_models_for_state(
    spec: StateSpec,
    *,
    pool: list[Path],
    model_row: ModelRowConfig,
) -> list[Path]:
    """Deterministic random sample of `_CAST_SIZE` paths from `pool`, seeded by spec identity.

    Same StateSpec + same model_row → same sample on every re-render, so a
    re-run of `smm render` reproduces the cast exactly. Distinct specs (any
    differing field in the cache-key payload) get distinct casts.

    Edge case: if the pool has ≤ `_CAST_SIZE` entries, returns a copy of the
    full pool (cast shrinks rather than crashing). Callers are non-legacy_rng
    only; legacy_rng=True takes the Random(42).sample path in render_brief
    directly.

    Coupling: the seed is derived from `_spec_cache_key`'s 8-hex digest. The
    digest is 32 bits of entropy — plenty for Mersenne Twister. If the cache
    key digest length or content ever changes, every cast assignment shifts;
    `test_sample_models_pinned_output_for_known_spec` is the regression guard.
    """
    if len(pool) <= _CAST_SIZE:
        return list(pool)
    seed = int(_spec_cache_key(spec, model_row=model_row, legacy_rng=False), 16)
    return random.Random(seed).sample(pool, _CAST_SIZE)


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

    outro_text = brief.outro.text if brief.outro is not None else None
    outro_cta = brief.outro.cta_subtitle if brief.outro is not None else None

    back_paths: list[Path] = []
    front_paths: list[Path] = []
    for i, spec in enumerate(state_specs):
        # Outro fields only contribute to the outro state's key; for non-outro
        # states they're constant inputs that don't affect the rendered PNG.
        is_outro = spec.kind == "outro"
        key = _spec_cache_key(
            spec,
            model_row=brief.compositor.model_row,
            legacy_rng=legacy_rng,
            outro_text=outro_text if is_outro else None,
            outro_cta_subtitle=outro_cta if is_outro else None,
        )
        back_p = OVERLAYS_DIR / f"state_{i:02d}_{key}_back.png"
        front_p = OVERLAYS_DIR / f"state_{i:02d}_{key}_front.png"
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
                pool_size = brief.compositor.model_pool_size
                pool = active_recolor_fn(spec.base, spec.contrast, pool_size)
                seg_models = _sample_models_for_state(
                    spec, pool=pool, model_row=brief.compositor.model_row,
                )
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
