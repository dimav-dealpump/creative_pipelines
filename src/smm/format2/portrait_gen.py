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
import logging
from pathlib import Path
from typing import Optional

from smm.format2.portrait_cache import Format2PortraitCache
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
    """Return the SHA-256 hex digest of `photo`'s raw bytes.

    Hashes file bytes (not decoded pixel data) so re-encoding the same
    image — even losslessly — produces a different identity, which is
    the desired cache-invalidation behavior.
    """
    p = Path(photo)
    try:
        data = p.read_bytes()
    except FileNotFoundError as e:
        raise Format2PortraitError(f"photo not found: {p}") from e
    except OSError as e:
        raise Format2PortraitError(f"cannot read photo {p}: {e}") from e
    return hashlib.sha256(data).hexdigest()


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
        dict mapping season name → absolute Path to RGBA PNG.

    Raises:
        Format2PortraitError on photo read failure, Gemini failure,
            or cache write failure. Partial cache state may persist
            (next call resumes from where the failure occurred).
    """
    raise NotImplementedError("filled in by Task 3 + Task 4")
