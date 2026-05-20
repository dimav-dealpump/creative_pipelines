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
import warnings
from pathlib import Path
from typing import Callable

from smm.brief import BriefValidationError, OutroTemplateConfig, ModelRowConfig, load_brief, validate_brief
from smm.compositor.ffmpeg_graph import brief_to_state_specs, compose
from smm.heygen.srt import parse_srt
from smm.overlays.compose_state import (
    StateSpec,
    render_caption_state,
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
    outro_template: OutroTemplateConfig | None = None,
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
      - outro_template fields (outro states only): clothes_clip_path + mtime,
        quiz_clip_path + mtime, and all tunables (phase_a_pip_pct,
        phase_b_quiz_pct, corner_margin_px, chroma_similarity, chroma_blend);
        ignored for non-outro states (caller passes None or outro_template=None)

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
    payload_parts = [
        spec.kind,
        spec.base or "",
        spec.contrast or "",
        spec.adj or "",
        f"row={model_row.slot_w}x{model_row.slot_h}o{model_row.overlap}y{model_row.y_offset}",
        f"legacy_rng={int(legacy_rng)}",
        "row_v2=1",  # FB9: bump invalidates pre-uniform-body-height cached PNGs
    ]
    if (spec.kind == "outro"
            and outro_template is not None
            and outro_template.clothes_clip_path is not None):
        from os import path as _ospath
        clothes_mtime = 0.0
        quiz_mtime = 0.0
        try:
            clothes_mtime = _ospath.getmtime(outro_template.clothes_clip_path)
        except OSError:
            pass
        if outro_template.quiz_clip_path is not None:
            try:
                quiz_mtime = _ospath.getmtime(outro_template.quiz_clip_path)
            except OSError:
                pass
        payload_parts.append(
            f"outro_template="
            f"clothes={outro_template.clothes_clip_path}|clothes_mtime={clothes_mtime:.0f}"
            f"|quiz={outro_template.quiz_clip_path}|quiz_mtime={quiz_mtime:.0f}"
            f"|pa={outro_template.phase_a_pip_pct}"
            f"|pb={outro_template.phase_b_quiz_pct}"
            f"|m={outro_template.corner_margin_px}"
            f"|cs={outro_template.chroma_similarity}|cb={outro_template.chroma_blend}"
        )
    payload = "|".join(payload_parts)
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
    speedup_override: float | None = None,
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

    effective_speedup = (
        speedup_override
        if speedup_override is not None
        else brief.compositor.speedup
    )
    if not (1.0 <= effective_speedup <= 2.0):
        raise RuntimeError(
            f"speedup must be in [1.0, 2.0]; got {effective_speedup!r}"
        )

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

    for spec in state_specs:
        if spec.kind == "outro" and (spec.end_s - spec.start_s) < 1.5:
            raise RuntimeError(
                f"outro state duration {spec.end_s - spec.start_s:.3f}s is too short "
                f"for the outro template; Phase A (clothes) requires at least 1.5s. "
                f"Extend the outro cue range in the brief so the outro window is ≥ 1.5s."
            )

    cutouts = sorted(p for p in CUTOUTS_DIR.glob("*.png") if not p.stem.startswith("_"))
    if len(cutouts) < 4:
        raise RuntimeError(
            f"need at least 4 cutouts in {CUTOUTS_DIR}; got {len(cutouts)}"
        )

    # Cap pool_size by the source cutout pool — recolor_for_segment can't
    # produce more unique recolored cutouts than there are source images
    # (one Gemini call per source). The brief default is 12; small repos may
    # have fewer source models (this repo currently has 9).
    effective_pool_size = min(brief.compositor.model_pool_size, len(cutouts))
    if effective_pool_size < brief.compositor.model_pool_size:
        warnings.warn(
            f"compositor.model_pool_size={brief.compositor.model_pool_size} exceeds "
            f"available source cutouts ({len(cutouts)} in {CUTOUTS_DIR}); "
            f"capping to {effective_pool_size}. Add more cutouts to grow the pool.",
            UserWarning,
            stacklevel=2,
        )

    legacy_rng_state: random.Random | None = random.Random(42) if legacy_rng else None
    active_recolor_fn: RecolorFn = recolor_fn if recolor_fn is not None else recolor_for_segment

    left_card_paths: list[Path] = []
    right_card_paths: list[Path] = []
    caption_paths: list[Path] = []
    models_row_paths: list[Path] = []
    outro_clothes_paths: list[Path] = []
    outro_quiz_paths: list[Path] = []

    for i, spec in enumerate(state_specs):
        is_outro = spec.kind == "outro"
        key = _spec_cache_key(
            spec,
            model_row=brief.compositor.model_row,
            legacy_rng=legacy_rng,
            outro_template=brief.compositor.outro_template if is_outro else None,
        )
        prefix = OVERLAYS_DIR / f"state_{i:02d}_{key}"

        # Per-element PNG paths. Non-outro states emit 4 layers (lc/rc/cap/mr);
        # outro states use video clip paths directly (outro_clothes/quiz).
        # The path lists always have one entry per state — for layers that don't apply,
        # the path is a placeholder (FilterInputs sentinel -1 marks the slot as skipped).
        lc_p = Path(f"{prefix}_left_card.png")
        rc_p = Path(f"{prefix}_right_card.png")
        cap_p = Path(f"{prefix}_caption.png")
        mr_p = Path(f"{prefix}_models_row.png")

        canvas_size = (CANVAS_W, CANVAS_H)
        cap_y = _caption_y_for_row(
            canvas_h=CANVAS_H,
            slot_h=brief.compositor.model_row.slot_h,
            y_offset=brief.compositor.model_row.y_offset,
        )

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
                    pool = active_recolor_fn(spec.base, spec.contrast, effective_pool_size)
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

        left_card_paths.append(lc_p)
        right_card_paths.append(rc_p)
        caption_paths.append(cap_p)
        models_row_paths.append(mr_p)
        # Outro template clip paths (only used for outro states; non-outro slots are
        # sentinel-skipped in FilterInputs, so the path content doesn't matter)
        ot = brief.compositor.outro_template
        clothes_p = Path(ot.clothes_clip_path) if (is_outro and ot.clothes_clip_path) else lc_p
        quiz_p = Path(ot.quiz_clip_path) if (is_outro and ot.quiz_clip_path) else lc_p
        outro_clothes_paths.append(clothes_p)
        outro_quiz_paths.append(quiz_p)

    has_outro = any(spec.kind == "outro" for spec in state_specs)
    try:
        compose(
            brief=brief, srt_cues=cues,
            matted_speaker=matted_tmp,
            left_card_overlays=left_card_paths,
            right_card_overlays=right_card_paths,
            caption_overlays=caption_paths,
            models_row_overlays=models_row_paths,
            outro_clothes_overlays=outro_clothes_paths if has_outro else None,
            outro_quiz_overlays=outro_quiz_paths if has_outro else None,
            out=out_path, fps=FPS,
            transition_s=brief.compositor.transition_s,
            speedup=effective_speedup,
        )
    finally:
        # Always clean up the matte — success or compose failure. ~2 GB per
        # render is too much to leak.
        matted_tmp.unlink(missing_ok=True)
    return out_path
