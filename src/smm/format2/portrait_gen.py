"""Seasonal portrait generation for format-2 reels.

Given one reference photo + the four-season prompt set, produce four
Gemini-stylized RGBA PNGs (one per season), cached by
(photo_sha, season, prompt_version, gemini_model). No silent fallback:
any Gemini failure on any season raises Format2PortraitError and aborts.

Workstream 5 (orchestrator) calls generate_seasonal_portraits() during
stage B and feeds the returned paths into the compositor's collage + reveal
overlay rendering.
"""
from __future__ import annotations

import hashlib
import io
import logging
from pathlib import Path
from typing import Optional

from PIL import Image, UnidentifiedImageError

from smm.format2.portrait_cache import Format2PortraitCache, PortraitCacheError
from smm.format2.seasons import SEASON_ORDER
from smm.paths import FORMAT2_PORTRAITS_CACHE_DIR
from smm.recolor.gemini import GeminiImageClient

_log = logging.getLogger(__name__)


class Format2PortraitError(RuntimeError):
    """Raised on photo-read or per-season Gemini/cache failures.

    Workstream 5 will wrap this in `Format2Error("portraits", run_dir, cause)`
    at the orchestrator boundary.
    """


def photo_hash(photo: Path) -> str:
    """Return the SHA-256 hex digest of `photo`'s raw bytes."""
    p = Path(photo)
    try:
        data = p.read_bytes()
    except FileNotFoundError as e:
        raise Format2PortraitError(f"photo not found: {p}") from e
    except OSError as e:
        raise Format2PortraitError(f"cannot read photo {p}: {e}") from e
    return hashlib.sha256(data).hexdigest()


def _load_photo_as_png_bytes(photo: Path) -> bytes:
    """Open `photo` via PIL and re-encode as PNG bytes.

    The Gemini image-edit API expects PNG bytes (see
    smm.recolor.gemini.GeminiImageClient.recolor signature). Re-encoding via
    PIL also normalizes EXIF orientation and strips metadata, so the bytes
    sent to Gemini are deterministic w.r.t. pixel content.
    """
    try:
        with Image.open(photo) as im:
            im.load()
            rgb = im.convert("RGB")
            buf = io.BytesIO()
            rgb.save(buf, format="PNG")
            return buf.getvalue()
    except (OSError, UnidentifiedImageError) as e:
        raise Format2PortraitError(
            f"cannot decode photo as image: {photo}: {e}"
        ) from e


def _default_model_name() -> str:
    """Return the model name that GeminiImageGenAIClient() would use by default."""
    from smm.recolor.gemini import GeminiImageGenAIClient
    return GeminiImageGenAIClient.DEFAULT_MODEL


def generate_seasonal_portraits(
    photo: Path,
    *,
    cache_dir: Optional[Path] = None,
    gemini: Optional[GeminiImageClient] = None,
    prompt_version: Optional[int] = None,
) -> dict[str, Path]:
    """Generate (or fetch from cache) one stylized portrait per season.

    Args:
        photo: path to the source reference image.
        cache_dir: where the persistent cache lives. Defaults to
            FORMAT2_PORTRAITS_CACHE_DIR.
        gemini: GeminiImageClient implementation. If None, a real
            GeminiImageGenAIClient is instantiated lazily on first cache miss.
        prompt_version: integer version of the season prompts. If None,
            taken from `assets/smm/seasons.json` via
            `smm.format2.seasons.prompt_version()`.

    Returns:
        dict mapping season name → absolute Path to RGBA PNG, with keys in
        SEASON_ORDER.

    Raises:
        Format2PortraitError on photo read failure, Gemini failure, or cache
            write failure. Partial cache state may persist (next call resumes
            from where the failure occurred).
    """
    cache_dir_p = Path(cache_dir) if cache_dir is not None else FORMAT2_PORTRAITS_CACHE_DIR
    cache = Format2PortraitCache(cache_dir_p)

    photo_p = Path(photo)
    sha = photo_hash(photo_p)

    if prompt_version is None:
        from smm.format2.seasons import prompt_version as _pv
        prompt_version = _pv()

    # Lazy: avoid both (a) Gemini SDK instantiation when every season is cached
    # and (b) reading the photo bytes off disk when no Gemini call is needed.
    _gemini: Optional[GeminiImageClient] = gemini
    model_name = _gemini.model if _gemini is not None else _default_model_name()
    _png_bytes_cache: Optional[bytes] = None
    _seasons_map: Optional[dict] = None

    results: dict[str, Path] = {}
    for season in SEASON_ORDER:
        hits = cache.lookup(
            photo_sha=sha,
            season=season,
            prompt_version=prompt_version,
            gemini_model=model_name,
        )
        if hits:
            results[season] = (cache.cache_dir / hits[0].output_path).resolve()
            continue

        # Cache miss — lazily load deps on first miss.
        if _gemini is None:
            from smm.recolor.gemini import GeminiImageGenAIClient
            _gemini = GeminiImageGenAIClient()
            # `_default_model_name()` returns the same `DEFAULT_MODEL` constant
            # that the ctor reads, so the refresh is a no-op today. Kept as a
            # safety net in case a future ctor accepts a model override.
            model_name = _gemini.model
        if _png_bytes_cache is None:
            _png_bytes_cache = _load_photo_as_png_bytes(photo_p)
        if _seasons_map is None:
            from smm.format2.seasons import get_seasons
            _, _seasons_map = get_seasons()

        prompt = _seasons_map[season].prompt
        _log.info("portrait_gen: cache miss season=%s; calling Gemini", season)
        try:
            edited = _gemini.recolor(source_png=_png_bytes_cache, prompt=prompt)
        except Exception as e:
            raise Format2PortraitError(
                f"Gemini stylize failed for season {season!r}: {e}"
            ) from e

        # Gemini returns RGB (no alpha); convert to RGBA for the cache invariant.
        rgba = edited.convert("RGBA")
        try:
            entry = cache.write_entry(
                rgba=rgba,
                photo_sha=sha,
                season=season,
                gemini_model=model_name,
                prompt_version=prompt_version,
            )
        except PortraitCacheError as e:
            raise Format2PortraitError(
                f"cache write failed for season {season!r}: {e}"
            ) from e
        results[season] = (cache.cache_dir / entry.output_path).resolve()

    return results
