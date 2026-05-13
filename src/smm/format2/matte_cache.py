"""sha256-keyed cache wrapper around smm.source_prep.matte.matte_speaker.

Public surface:
    matte_template(template, *, cache_dir=None) -> Path
    template_sha(template) -> str
    Format2MatteError

The cache exists because RVM matting of the 22 MB template takes minutes
on CPU and is deterministic per template-bytes. Cache hits return in
milliseconds.
"""
from __future__ import annotations

import hashlib
import logging
from pathlib import Path
from typing import Optional

from smm.paths import FORMAT2_MATTE_CACHE_DIR

_log = logging.getLogger(__name__)


class Format2MatteError(RuntimeError):
    """Raised on template read failure or RVM matting failure."""


def template_sha(template: Path) -> str:
    """Return the SHA-256 hex digest of `template`'s raw bytes (64 chars).

    Hashes file bytes (not decoded frames) so re-encoding the same source
    even losslessly invalidates the cache, which is the desired behavior
    (the matte is keyed to the encoded template that the compositor will
    overlay against — any pixel drift breaks alignment).
    """
    p = Path(template)
    try:
        data = p.read_bytes()
    except FileNotFoundError as e:
        raise Format2MatteError(f"template not found: {p}") from e
    except OSError as e:
        raise Format2MatteError(f"cannot read template {p}: {e}") from e
    return hashlib.sha256(data).hexdigest()


def matte_template(
    template: Path,
    *,
    cache_dir: Optional[Path] = None,
) -> Path:
    """Return a cached ProRes 4444 matte MOV for `template`, building on miss.

    Args:
        template: path to the source MP4 to matte. Read for byte hash.
        cache_dir: where to look for / write cached MOVs. Defaults to
            FORMAT2_MATTE_CACHE_DIR.

    Returns:
        Absolute path to the cached matte MOV (cache_dir/<sha[:12]>.mov).

    Raises:
        Format2MatteError: on template-read failure, RVM/ffmpeg failure,
            or atomic-replace failure.
    """
    template_p = Path(template)
    cache_dir_p = Path(cache_dir) if cache_dir is not None else FORMAT2_MATTE_CACHE_DIR

    sha = template_sha(template_p)
    cached = (cache_dir_p / f"{sha[:12]}.mov").resolve()

    # Cache hit: non-empty file on disk → trust it.
    if cached.is_file() and cached.stat().st_size > 0:
        _log.info("matte_template: cache hit for %s → %s", template_p.name, cached)
        return cached

    cache_dir_p.mkdir(parents=True, exist_ok=True)
    _log.info("matte_template: cache miss for %s; running RVM → %s", template_p.name, cached)

    # Lazy import so that importing this module doesn't pull torch transitively
    # for the cache-hit case (mirrors the matte_speaker lazy-import pattern).
    from smm.source_prep.matte import MatteError, matte_speaker
    try:
        matte_speaker(src=template_p, out=cached, force=True)
    except MatteError as e:
        raise Format2MatteError(str(e)) from e
    except Exception as e:  # noqa: BLE001 — surface unexpected RVM/ffmpeg failures
        raise Format2MatteError(
            f"unexpected error matting {template_p}: {e}"
        ) from e

    if not cached.is_file() or cached.stat().st_size == 0:
        raise Format2MatteError(
            f"matte_speaker returned without producing output at {cached}"
        )
    return cached
