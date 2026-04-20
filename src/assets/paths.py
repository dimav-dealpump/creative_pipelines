"""Helpers for resolving stored asset paths to existing on-disk files.

Ingest stores ``AssetRecord.file_path`` using whatever ``settings.assets_dir``
was at ingest time — ``./assets`` (relative) for local runs or
``/app/assets`` (absolute) inside the container. A process whose CWD differs
from the ingest CWD can't resolve the relative form, so consumers should
normalise via :func:`resolve_asset_video_path`.
"""
from __future__ import annotations

from pathlib import Path


def resolve_asset_video_path(
    file_path: str, filename: str, assets_dir: str | Path,
) -> Path | None:
    """Resolve a stored asset ``file_path`` to an existing absolute path, or None.

    Candidates tried, in order:
      1. ``file_path`` itself, when absolute and present.
      2. ``assets_dir.parent / file_path`` — i.e. when file_path is
         ``"assets/scenes/x.mp4"`` and assets_dir is ``/app/assets``, this
         yields ``/app/assets/scenes/x.mp4``.
      3. ``Path.cwd() / file_path`` — current working directory.
      4. ``assets_dir / "scenes" / filename`` — filename fallback for
         mis-prefixed stored paths.
    """
    p = Path(file_path)
    if p.is_absolute() and p.exists():
        return p.resolve()

    assets_dir = Path(assets_dir).resolve()
    candidates = [
        assets_dir.parent / file_path,
        Path.cwd() / file_path,
        assets_dir / "scenes" / filename,
    ]
    for candidate in candidates:
        if candidate.exists():
            return candidate.resolve()
    return None
