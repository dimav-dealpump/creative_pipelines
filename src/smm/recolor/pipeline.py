"""Cache-first Gemini recolor + RVM rematte orchestration.

Public entry: recolor_for_segment(
    base, contrast, n,
    *, source_cutouts=None, cache_dir=None, gemini=None,
    rematte_fn=None, palette=None,
) -> list[Path].

Lifecycle for one segment:
    1. Load cache; filter for (base, contrast, _PROMPT_VERSION).
    2. If cache supplies >= n entries → return the first n PNG paths.
    3. Else: pick (n - cached) source cutouts (sorted by src_idx, skipping
       already-cached indices) and call Gemini → rematte → cache.write_entry
       for each. Then return the union.

Failure surface:
    Gemini error          → RecolorError (wraps original)
    Rematte error         → RecolorError (wraps original); no cache write
    Source cutout missing → RecolorError with path
    n > pool size         → RecolorError with counts

Concurrency: serial in v1 (see design Q5).
"""
from __future__ import annotations

import logging
import re
from pathlib import Path
from typing import Callable

from PIL import Image

from smm.paths import CUTOUTS_DIR, RECOLORED_CACHE_DIR
from smm.recolor.cache import CacheError, RecolorCache
from smm.recolor.gemini import GeminiImageClient, GeminiImageGenAIClient
from smm.source_prep.matte import matte_image

_log = logging.getLogger("smm.recolor")


_PROMPT_VERSION: int = 3
"""Bump when the prompt template below changes.

Older cache entries remain on disk (they are not auto-pruned), but
RecolorCache.lookup filters them out. To roll back, re-set the constant.

History:
- v1: name + hex anchor format ("blue (#0053a0)").
- v2 (FB5, 2026-05-06): hex-only format ("the color #0053a0") to drop name
  ambiguity. See docs/superpowers/specs/2026-05-06-smm-demo-feedback-tasks.md.
- v3 (2026-05-06): drop "top + accents" garment assumption — now garment-
  agnostic ("outfit using A and B"). v2 biased Gemini to reinterpret
  dresses/jumpsuits as tops.
"""


_PROMPT_TEMPLATE = (
    "Recolor this person's outfit using {base_display} and {contrast_display}. "
    "Preserve the pose, face, hair and body. "
    "Photorealistic, fashion editorial style."
)


_SOURCE_FILENAME_RE = re.compile(r"^\d+\.png$", re.IGNORECASE)
"""Restrict the default source pool to digit-only filenames so cached `src_idx`
stays stable across runs: `_preview.png` and any hand-named cutouts (e.g.
`model_a.png`) would shift positions if a numeric file were renamed away.
The pool's identity is the contract — see _list_default_source_cutouts."""


class RecolorError(RuntimeError):
    """Raised by recolor_for_segment on any failure (Gemini / rematte / cache / pool size)."""


RematteFn = Callable[[Image.Image], Image.Image]
"""Type alias: takes RGB PIL → returns RGBA PIL. Pipeline injects this so tests
swap RVM for a stub. Production default: smm.source_prep.matte.matte_image."""


def _list_default_source_cutouts() -> list[Path]:
    """Return sorted PNGs in CUTOUTS_DIR matching ^\\d+\\.png$ (skips _preview.png).

    Files that exist but don't match the regex are warned about — silent skips
    have masked typos and renamed-but-not-removed files in past runs.
    """
    if not CUTOUTS_DIR.is_dir():
        raise RecolorError(f"source cutout dir does not exist: {CUTOUTS_DIR}")
    matched: list[Path] = []
    skipped: list[str] = []
    for p in CUTOUTS_DIR.iterdir():
        if not p.is_file():
            continue
        if _SOURCE_FILENAME_RE.match(p.name):
            matched.append(p)
        else:
            skipped.append(p.name)
    if skipped:
        _log.warning(
            "source cutout pool skipped %d non-numeric file(s) in %s: %s",
            len(skipped), CUTOUTS_DIR, sorted(skipped),
        )
    return sorted(matched)


def _format_color_display(name: str, palette_hex: str | None) -> str:
    """Build the substitution string for {base_display} / {contrast_display}.

    With hex available: '#d01c1f' — Gemini's only color anchor. Names are
    dropped because they introduce training-distribution ambiguity (e.g. "red"
    in Gemini's prior may not match the SMM palette's #d01c1f).
    Without hex (e.g. tests pass a stub palette without the key): just the name.

    Note: unlike v1 (which combined name and hex as "name (#rrggbb)"), v2
    returns hex alone when available — names are intentionally dropped from
    the prompt. Falsy palette_hex (None or empty string) falls through to the
    name as a safety net for partial palettes; in production the SMM palette
    dict always maps every key to a real `#rrggbb` value.
    """
    if palette_hex:
        return palette_hex
    return name


def recolor_for_segment(
    base: str,
    contrast: str,
    n: int,
    *,
    source_cutouts: list[Path] | None = None,
    cache_dir: Path | None = None,
    gemini: GeminiImageClient | None = None,
    rematte_fn: RematteFn | None = None,
    palette: dict[str, str] | None = None,
) -> list[Path]:
    """Return n PNG paths of cutouts recolored to (base, contrast).

    Cache-first: hits Gemini only for missing entries.

    Args:
        base, contrast: palette keys (lower-case, no underscores).
        n: number of cutouts the caller needs (>= 1).
        source_cutouts: candidate source PNGs. Defaults to all matching
            files under assets/smm/models/cutouts/. The pool's identity must
            be stable across calls for the same (base, contrast) pair —
            cached `src_idx` is the 1-based position in this sorted list,
            so adding/removing/renaming files re-keys the pool and the
            `src_cutout_path` recorded in older manifest rows will no
            longer match the current source at that index.
        cache_dir: where the manifest + recolored PNGs live. Defaults to
            assets/smm/recolored_cache/.
        gemini: GeminiImageClient implementation. Defaults to the real
            google-genai adapter.
        rematte_fn: RGB-PIL → RGBA-PIL function. Defaults to
            smm.source_prep.matte.matte_image.
        palette: optional name → hex map; used to build the {base_display} /
            {contrast_display} prompt anchors. Defaults to None (name-only).

    Raises:
        RecolorError on any failure. No partial cache writes on error.
    """
    if n < 1:
        raise RecolorError(f"n must be >= 1; got {n}")

    sources = list(source_cutouts) if source_cutouts is not None else _list_default_source_cutouts()
    if not sources:
        raise RecolorError("source cutout pool is empty — no candidates to recolor")
    sources = sorted(sources)
    for p in sources:
        if not Path(p).is_file():
            raise RecolorError(f"source cutout missing: {p}")

    cache = RecolorCache(cache_dir if cache_dir is not None else RECOLORED_CACHE_DIR)
    gemini_client = gemini if gemini is not None else GeminiImageGenAIClient()
    active_model = getattr(
        gemini_client, "model", GeminiImageGenAIClient.DEFAULT_MODEL,
    )
    cached = cache.lookup(
        base=base, contrast=contrast,
        prompt_version=_PROMPT_VERSION, gemini_model=active_model,
    )
    cached_indices = {e.src_idx for e in cached}

    _log.info(
        "recolor_for_segment(base=%s, contrast=%s, n=%d): cache_hits=%d gemini_calls=%d model=%s",
        base, contrast, n, min(len(cached), n), max(0, n - len(cached)), active_model,
    )

    # Cache fully covers demand → return the first n cached PNGs.
    if len(cached) >= n:
        return [Path(cache.cache_dir) / e.output_path for e in cached[:n]]

    needed = n - len(cached)
    # Choose deterministic next src_idx values: sorted ascending, skipping cached.
    candidate_indices = [i for i in range(1, len(sources) + 1) if i not in cached_indices]
    if len(candidate_indices) < needed:
        raise RecolorError(
            f"requested {n} cutouts ({needed} fresh + {len(cached)} cached) "
            f"but only {len(candidate_indices)} fresh sources available "
            f"in pool of {len(sources)} for ({base}, {contrast})"
        )

    rematte = rematte_fn if rematte_fn is not None else matte_image

    base_display = _format_color_display(base, (palette or {}).get(base))
    contrast_display = _format_color_display(contrast, (palette or {}).get(contrast))
    prompt = _PROMPT_TEMPLATE.format(
        base_display=base_display, contrast_display=contrast_display,
    )

    new_entries = []
    for src_idx in candidate_indices[:needed]:
        src_path = sources[src_idx - 1]
        png_bytes = src_path.read_bytes()
        _log.info("gemini_call src_idx=%d (%s, %s)", src_idx, base, contrast)
        try:
            rgb_or_rgba = gemini_client.recolor(source_png=png_bytes, prompt=prompt)
        except Exception as e:
            raise RecolorError(
                f"Gemini recolor failed for src_idx={src_idx} "
                f"({base}, {contrast}): {type(e).__name__}: {e}"
            ) from e
        # Gemini may return RGB or RGBA; rematte_fn requires RGB.
        rgb = rgb_or_rgba.convert("RGB")
        try:
            rgba = rematte(rgb)
        except Exception as e:
            raise RecolorError(
                f"rematte failed for src_idx={src_idx} ({base}, {contrast}): "
                f"{type(e).__name__}: {e}"
            ) from e
        if rgba.mode != "RGBA":
            raise RecolorError(
                f"rematte_fn must return mode 'RGBA'; got {rgba.mode!r} "
                f"for src_idx={src_idx}"
            )
        _log.info("rematted src_idx=%d mode=%s size=%s", src_idx, rgba.mode, rgba.size)
        try:
            entry = cache.write_entry(
                rematted_rgba=rgba,
                base=base, contrast=contrast, src_idx=src_idx,
                src_cutout_path=str(src_path),
                gemini_model=active_model,
                prompt_version=_PROMPT_VERSION,
            )
        except CacheError as e:
            raise RecolorError(
                f"cache write failed for src_idx={src_idx}: {e}"
            ) from e
        new_entries.append(entry)

    _log.info(
        "recolor_for_segment(%s, %s) wrote %d new entries; cache_dir=%s",
        base, contrast, len(new_entries), cache.cache_dir,
    )

    # Return cached + newly written, in src_idx order, capped at n.
    all_entries = sorted(cached + new_entries, key=lambda e: e.src_idx)
    return [Path(cache.cache_dir) / e.output_path for e in all_entries[:n]]
