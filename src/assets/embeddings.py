"""Asset embedding service — content (SigLIP 2) and style (HSV+stats) embeddings.

Provides two embedding types:
1. Content embedding (1152d) via SigLIP 2 — semantic understanding of WHAT is in a clip.
2. Style embedding (149d) via HSV histograms + statistics — captures HOW a clip looks
   (color palette, brightness, contrast) independently of content.

The content embedding enables text-to-image retrieval ("woman applying makeup").
The style embedding enables visual consistency filtering (keep clips with similar
color grading, brightness, and tone).
"""
from __future__ import annotations

import json
import logging
import subprocess
import tempfile
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
from PIL import Image

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Dataclasses
# ---------------------------------------------------------------------------


@dataclass
class AssetEmbeddings:
    """Combined embeddings for a single video asset."""

    content_embedding: np.ndarray  # 1152d SigLIP 2
    style_embedding: np.ndarray  # 149d HSV histogram + stats
    keyframe_embeddings: list[np.ndarray]  # per-frame SigLIP embeddings


# ---------------------------------------------------------------------------
# Frame extraction (ffmpeg-based, consistent with ADR-001)
# ---------------------------------------------------------------------------


def _probe_duration(path: Path) -> float:
    """Get media duration in seconds via ffprobe."""
    result = subprocess.run(
        [
            "ffprobe", "-v", "quiet",
            "-print_format", "json",
            "-show_format", str(path),
        ],
        capture_output=True, text=True,
    )
    if result.returncode != 0:
        raise RuntimeError(f"ffprobe failed for {path}: {result.stderr}")
    data = json.loads(result.stdout)
    return float(data["format"]["duration"])


def extract_frames(video_path: Path, num_frames: int = 3) -> list[Image.Image]:
    """Extract evenly-spaced frames from a video as PIL Images.

    Frames are extracted at positions: 25%, 50%, 75% for num_frames=3,
    or evenly spaced across the video duration in general.
    Uses ffmpeg to seek and decode a single frame at each timestamp.
    """
    duration = _probe_duration(video_path)
    if num_frames < 1:
        raise ValueError("num_frames must be >= 1")

    # Compute timestamps: evenly spaced, avoiding exact start/end
    timestamps = [
        duration * (i + 1) / (num_frames + 1)
        for i in range(num_frames)
    ]

    frames: list[Image.Image] = []
    with tempfile.TemporaryDirectory() as tmp_dir:
        for i, ts in enumerate(timestamps):
            frame_path = Path(tmp_dir) / f"frame_{i}.png"
            result = subprocess.run(
                [
                    "ffmpeg", "-y",
                    "-ss", f"{ts:.3f}",
                    "-i", str(video_path),
                    "-frames:v", "1",
                    "-q:v", "2",
                    str(frame_path),
                ],
                capture_output=True, text=True,
            )
            if result.returncode != 0:
                raise RuntimeError(
                    f"Frame extraction failed at {ts:.3f}s: {result.stderr}"
                )
            frames.append(Image.open(frame_path).copy())

    return frames
