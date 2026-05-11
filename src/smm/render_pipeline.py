"""Brief → reel.mp4 rendering pipeline.

Pure function form of the legacy `cli_render.render_cmd`. The CLI handler
is now a thin wrapper that converts argparse Namespace → these kwargs and
maps exceptions to exit codes; the orchestrator (sub-spec 07) calls this
function directly without going through argparse.
"""
from __future__ import annotations

import hashlib
import random
import tempfile
from pathlib import Path
from typing import Callable

from smm.brief import BriefValidationError, ModelRowConfig, load_brief, validate_brief
from smm.compositor.ffmpeg_graph import brief_to_state_specs, compose
from smm.heygen.srt import parse_srt
from smm.overlays.compose_state import (
    StateSpec,
    render_caption_state,
    render_cta_state,
    render_endcard_hero_state,
    render_endcard_mockup_state,
    render_left_card_state,
    render_models_row_state,
    render_right_card_state,
)
from smm.pantone import load_palette
from smm.paths import CUTOUTS_DIR, OVERLAYS_DIR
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
        "row_v2=1",  # FB9: bump invalidates pre-uniform-body-height cached PNGs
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


def _sample_hero_for_outro(
    spec: StateSpec,
    *,
    pool: list[Path],
    model_row: ModelRowConfig,
) -> Path:
    """Pick one hero cutout from `pool` deterministically for a given outro spec.

    Seed derives from the outro state's `_spec_cache_key` digest — same
    mechanism as `_sample_models_for_state` (FB3). Same outro spec + same
    pool → same hero on every re-render.

    Caller contract: `pool` non-empty (the render pipeline guarantees this
    via `recolor_for_segment(...)` returning at least one cutout).

    Raises:
        RuntimeError: empty pool (defensive — should not happen in production).
    """
    if not pool:
        raise RuntimeError("_sample_hero_for_outro: pool is empty")
    seed = int(_spec_cache_key(spec, model_row=model_row, legacy_rng=False), 16)
    return random.Random(seed).choice(pool)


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

    # Matte is intermediate work — write to a tempfile, delete after compose.
    # No persistent matte cache: the prior global cache silently served stale
    # matte across briefs (and hogged ~2 GB on disk per video).
    matted_tmp = Path(tempfile.mkstemp(prefix="smm_matte_", suffix=".mov")[1])
    # tempfile.mkstemp leaves an open fd-backed empty file; matte_speaker would
    # short-circuit on `out.exists()`. Remove the placeholder so the rebuild path
    # runs unconditionally — `force=rebuild_matte` retained for parity with the
    # render_brief flag, though it's now a no-op given the empty start.
    matted_tmp.unlink(missing_ok=True)
    matte_speaker(src=src_video, out=matted_tmp, force=rebuild_matte)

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

    left_card_paths: list[Path] = []
    right_card_paths: list[Path] = []
    caption_paths: list[Path] = []
    models_row_paths: list[Path] = []
    cta_paths: list[Path] = []
    endcard_mockup_paths: list[Path] = []
    endcard_hero_paths: list[Path] = []

    for i, spec in enumerate(state_specs):
        is_outro = spec.kind == "outro"
        key = _spec_cache_key(
            spec,
            model_row=brief.compositor.model_row,
            legacy_rng=legacy_rng,
            outro_text=outro_text if is_outro else None,
            outro_cta_subtitle=outro_cta if is_outro else None,
        )
        prefix = OVERLAYS_DIR / f"state_{i:02d}_{key}"

        # Per-element PNG paths. Non-outro states emit 4 layers; outro emits 1
        # (cta only). Both branches still write transparent PNGs for the
        # other-mode layers so build_filter_complex always has an input file.
        lc_p = Path(f"{prefix}_left_card.png")
        rc_p = Path(f"{prefix}_right_card.png")
        cap_p = Path(f"{prefix}_caption.png")
        mr_p = Path(f"{prefix}_models_row.png")
        cta_p = Path(f"{prefix}_cta.png")
        endcard_mockup_p = Path(f"{prefix}_endcard_mockup.png")
        endcard_hero_p = Path(f"{prefix}_endcard_hero.png")

        cta_title = brief.outro.text if is_outro and brief.outro is not None else None
        cta_subtitle = brief.outro.cta_subtitle if is_outro and brief.outro is not None else None

        canvas_size = (CANVAS_W, CANVAS_H)
        cap_y = _caption_y_for_row(
            canvas_h=CANVAS_H,
            slot_h=brief.compositor.model_row.slot_h,
            y_offset=brief.compositor.model_row.y_offset,
        )

        # Per-state writes are gated by kind: non-outro states write 4 PNGs
        # (lc/rc/cap/mr); outro states write 1 PNG (cta). The path lists
        # always have one entry per state — for layers that don't apply,
        # the path is recorded but never written/read.
        # (FilterInputs sentinel -1 in build_filter_complex marks the slot as skipped.)
        if not is_outro:
            if rebuild_overlays or not lc_p.exists():
                render_left_card_state(spec, palette=palette, canvas_size=canvas_size).save(lc_p)
            if rebuild_overlays or not rc_p.exists():
                render_right_card_state(spec, palette=palette, canvas_size=canvas_size).save(rc_p)
            if rebuild_overlays or not cap_p.exists():
                render_caption_state(
                    spec, palette=palette, canvas_size=canvas_size, caption_y=cap_y,
                ).save(cap_p)
            if rebuild_overlays or not mr_p.exists():
                # Cutouts are resolved lazily — only when the models_row PNG
                # actually needs to be rendered (cache miss or rebuild forced).
                if legacy_rng_state is not None:
                    seg_models: list[Path] = legacy_rng_state.sample(cutouts, k=4)
                else:
                    pool_size = brief.compositor.model_pool_size
                    pool = active_recolor_fn(spec.base, spec.contrast, pool_size)
                    seg_models = _sample_models_for_state(
                        spec, pool=pool, model_row=brief.compositor.model_row,
                    )
                render_models_row_state(
                    spec, cutouts=seg_models, canvas_size=canvas_size,
                    slot_w=brief.compositor.model_row.slot_w,
                    slot_h=brief.compositor.model_row.slot_h,
                    overlap=brief.compositor.model_row.overlap,
                    y_offset=brief.compositor.model_row.y_offset,
                ).save(mr_p)
        else:
            if rebuild_overlays or not cta_p.exists():
                render_cta_state(
                    spec, canvas_size=canvas_size, cta_y=1380,
                    cta_title=cta_title, cta_subtitle=cta_subtitle,
                ).save(cta_p)
            # FB7: endcard layers (mockup + hero) for outro state.
            if rebuild_overlays or not endcard_mockup_p.exists():
                render_endcard_mockup_state(
                    spec,
                    mockup_path=Path(brief.compositor.endcard.mockup_path),
                    mockup_box=brief.compositor.endcard.mockup_box,
                    canvas_size=canvas_size,
                ).save(endcard_mockup_p)
            if rebuild_overlays or not endcard_hero_p.exists():
                # Hero comes from the LAST segment's recolored pool.
                last_seg = brief.segments[-1]
                pool_size = brief.compositor.model_pool_size
                hero_pool = active_recolor_fn(
                    last_seg.base, last_seg.halves[0].contrast, pool_size,
                )
                hero_cutout = _sample_hero_for_outro(
                    spec, pool=hero_pool, model_row=brief.compositor.model_row,
                )
                render_endcard_hero_state(
                    spec,
                    hero_cutout=hero_cutout,
                    hero_box=brief.compositor.endcard.hero_box,
                    canvas_size=canvas_size,
                ).save(endcard_hero_p)

        left_card_paths.append(lc_p)
        right_card_paths.append(rc_p)
        caption_paths.append(cap_p)
        models_row_paths.append(mr_p)
        cta_paths.append(cta_p)
        endcard_mockup_paths.append(endcard_mockup_p)
        endcard_hero_paths.append(endcard_hero_p)

    has_outro = any(spec.kind == "outro" for spec in state_specs)
    try:
        compose(
            brief=brief, srt_cues=cues,
            matted_speaker=matted_tmp,
            left_card_overlays=left_card_paths,
            right_card_overlays=right_card_paths,
            caption_overlays=caption_paths,
            models_row_overlays=models_row_paths,
            cta_overlays=cta_paths,
            endcard_mockup_overlays=endcard_mockup_paths if has_outro else None,
            endcard_hero_overlays=endcard_hero_paths if has_outro else None,
            out=out_path, fps=FPS,
            transition_s=brief.compositor.transition_s,
        )
    finally:
        # Always clean up the matte — success or compose failure. ~2 GB per
        # render is too much to leak.
        matted_tmp.unlink(missing_ok=True)
    return out_path
