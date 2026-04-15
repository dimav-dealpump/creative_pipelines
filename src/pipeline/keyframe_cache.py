"""On-demand keyframe JPEG extraction with filesystem cache.

KeyframeRecord stores only embeddings; the vision judge needs actual image
bytes. This module extracts a single frame at a given timestamp from a
source video using ffmpeg and caches the result on disk, keyed by
(asset_id, mtime_ns, timestamp). Cache dir is process-wide and survives runs.

The cache filename encodes ``st_mtime_ns`` of the source video so that
re-ingesting a file with the same asset id but different content (edit
workflow) never returns a stale frame.
"""
from __future__ import annotations

import logging
import subprocess
from pathlib import Path
from uuid import UUID

logger = logging.getLogger(__name__)

DEFAULT_CACHE_DIR = Path("/tmp/creative_pipeline_keyframe_cache")


def extract_keyframe(
    asset_id: UUID | str,
    video_path: Path,
    timestamp_sec: float,
    cache_dir: Path = DEFAULT_CACHE_DIR,
) -> Path | None:
    """Return a path to a JPEG frame for (asset_id, timestamp), extracting if needed.

    The cache key incorporates the source file's ``st_mtime_ns`` so that
    re-ingesting a file with the same *asset_id* but different content
    produces a fresh extraction rather than returning a stale cached frame.

    Returns None on any failure (missing source, ffmpeg error) so callers can
    degrade gracefully to text-only judging.
    """
    cache_dir.mkdir(parents=True, exist_ok=True)
    if not video_path.exists():
        logger.warning("keyframe source missing: %s", video_path)
        return None
    mtime_ns = video_path.stat().st_mtime_ns
    out = cache_dir / f"{asset_id}_{mtime_ns}_{timestamp_sec:.3f}.jpg"
    if out.exists() and out.stat().st_size > 0:
        return out
    try:
        proc = subprocess.run(
            [
                "ffmpeg", "-y",
                "-ss", f"{max(0.0, timestamp_sec):.3f}",
                "-i", str(video_path),
                "-frames:v", "1",
                "-q:v", "3",
                str(out),
            ],
            capture_output=True, timeout=15,
        )
    except (subprocess.TimeoutExpired, FileNotFoundError) as e:
        logger.warning("ffmpeg failed for %s@%.3f: %s", asset_id, timestamp_sec, e)
        return None
    if proc.returncode != 0 or not out.exists() or out.stat().st_size == 0:
        logger.warning(
            "ffmpeg non-zero for %s@%.3f: %s",
            asset_id, timestamp_sec, proc.stderr.decode(errors="ignore")[:200],
        )
        return None
    return out
