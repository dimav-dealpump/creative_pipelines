"""SFX library helpers for the compositor.

Enumerates `assets/smm/sfx/whoosh_*.mp3` and assigns one sample per
state-boundary deterministically (boundary_index % library_size).

Library files are only opened by ffmpeg downstream — these helpers just
list and return paths.
"""
from __future__ import annotations

from pathlib import Path


class SfxLibraryError(RuntimeError):
    """Raised when the SFX library is missing, empty, or unreadable."""


def list_sfx_library(sfx_dir: Path) -> list[Path]:
    """Return sorted `whoosh_*.mp3` files under `sfx_dir`.

    Raises:
        SfxLibraryError: directory does not exist, or contains no whoosh_*.mp3.
    """
    if not sfx_dir.is_dir():
        raise SfxLibraryError(f"SFX library directory does not exist: {sfx_dir}")
    matched = sorted(p for p in sfx_dir.glob("whoosh_*.mp3") if p.is_file())
    if not matched:
        raise SfxLibraryError(
            f"SFX library at {sfx_dir} contains no whoosh_*.mp3 files; "
            f"add samples or set brief.compositor.sfx.enabled=False"
        )
    return matched


def pick_sample_for_boundary(library: list[Path], boundary_idx: int) -> Path:
    """Pick library[boundary_idx % len(library)].

    Raises:
        SfxLibraryError: library is empty.
        ValueError: boundary_idx is negative.
    """
    if not library:
        raise SfxLibraryError("cannot pick from empty SFX library")
    if boundary_idx < 0:
        raise ValueError(f"boundary_idx must be non-negative; got {boundary_idx}")
    return library[boundary_idx % len(library)]
