"""sha256-keyed cache wrapper around smm.source_prep.matte.matte_speaker.

Public surface:
    matte_template(template, *, cache_dir=None) -> Path
    template_sha(template) -> str
    Format2MatteError

The cache exists because RVM matting of the 22 MB template takes minutes
on CPU and is deterministic per template-bytes. Cache hits return in
milliseconds. WS5 (orchestrator) calls this during stage C.
"""
from __future__ import annotations

import hashlib
import logging
from pathlib import Path
from typing import Optional

_log = logging.getLogger(__name__)


class Format2MatteError(RuntimeError):
    """Raised on template read failure or RVM matting failure.

    Workstream 5 will wrap this in `Format2Error("matte", run_dir, cause)`
    at the orchestrator boundary.
    """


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
        cache_dir: where to look for and write cached MOVs. Defaults to
            FORMAT2_MATTE_CACHE_DIR (assets/smm/format2_matte_cache/).

    Returns:
        Absolute path to the cached matte MOV (cache_dir/<sha[:12]>.mov).

    Raises:
        Format2MatteError: on template-read failure, RVM/ffmpeg failure,
            or atomic-replace failure.
    """
    raise NotImplementedError("filled in by Task 6")
