"""Asset ingestor — scene detection, splitting, embedding, and database storage.

Implements Option C hybrid storage:
- Original videos copied to ASSETS_DIR/originals/ and tracked in source_videos table.
- Scene clips split to ASSETS_DIR/scenes/ and tracked in assets table with embeddings.
"""
from __future__ import annotations

import hashlib
import json
import logging
import shutil
import subprocess
import uuid
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from src.assets.database import AssetDatabase, AssetRecord, SourceVideoRecord
from src.assets.embeddings import EmbeddingService

logger = logging.getLogger(__name__)

# Predefined scene description tags for auto-tagging
AUTO_TAG_DESCRIPTIONS = [
    "product_closeup",
    "lifestyle_outdoor",
    "lifestyle_indoor",
    "abstract_motion",
    "transition",
    "talking_head",
    "food",
    "beauty",
    "app_screen",
    "urban",
    "nature",
    "fitness",
    "fashion",
    "unboxing",
    "testimonial",
]

VIDEO_EXTENSIONS = {".mp4", ".mov", ".webm"}


def _ffprobe_metadata(path: Path) -> dict:
    """Extract video metadata via ffprobe.

    Returns dict with: duration_seconds, resolution_w, resolution_h, fps, file_size_bytes.
    """
    result = subprocess.run(
        [
            "ffprobe", "-v", "quiet",
            "-print_format", "json",
            "-show_format", "-show_streams",
            str(path),
        ],
        capture_output=True, text=True,
    )
    if result.returncode != 0:
        raise RuntimeError(f"ffprobe failed for {path}: {result.stderr}")

    data = json.loads(result.stdout)

    # Find video stream
    video_stream = None
    for stream in data.get("streams", []):
        if stream.get("codec_type") == "video":
            video_stream = stream
            break

    if video_stream is None:
        raise RuntimeError(f"No video stream found in {path}")

    # Parse fps from r_frame_rate (e.g. "30/1" or "30000/1001")
    fps_str = video_stream.get("r_frame_rate", "0/1")
    num, den = fps_str.split("/")
    fps = float(num) / float(den) if float(den) > 0 else 0.0

    return {
        "duration_seconds": float(data["format"]["duration"]),
        "resolution_w": int(video_stream["width"]),
        "resolution_h": int(video_stream["height"]),
        "fps": fps,
        "file_size_bytes": int(data["format"]["size"]),
    }


def _detect_scenes(video_path: Path, threshold: float = 27.0) -> list[tuple[float, float]]:
    """Detect scene boundaries using PySceneDetect ContentDetector.

    Returns list of (start_sec, end_sec) tuples. If no cuts detected,
    returns a single scene spanning the whole video.
    """
    from scenedetect import open_video, SceneManager
    from scenedetect.detectors import ContentDetector

    video = open_video(str(video_path))
    scene_manager = SceneManager()
    scene_manager.add_detector(ContentDetector(threshold=threshold))
    scene_manager.detect_scenes(video)
    scene_list = scene_manager.get_scene_list()

    if not scene_list:
        # No cuts detected — whole video is one scene
        duration = video.duration.get_seconds()
        return [(0.0, duration)]

    return [(s[0].get_seconds(), s[1].get_seconds()) for s in scene_list]


def _split_and_reencode(
    input_path: Path,
    output_path: Path,
    start_sec: float,
    end_sec: float,
) -> None:
    """Split a segment from input and re-encode to uniform format.

    Output: 1080x1920 (vertical), 30fps, libx264, aac.
    """
    duration = end_sec - start_sec
    result = subprocess.run(
        [
            "ffmpeg", "-y",
            "-ss", f"{start_sec:.3f}",
            "-i", str(input_path),
            "-t", f"{duration:.3f}",
            "-vf", "scale=1080:1920:force_original_aspect_ratio=decrease,pad=1080:1920:(ow-iw)/2:(oh-ih)/2",
            "-r", "30",
            "-c:v", "libx264", "-preset", "medium", "-crf", "23",
            "-c:a", "aac", "-b:a", "128k",
            "-pix_fmt", "yuv420p",
            "-movflags", "+faststart",
            str(output_path),
        ],
        capture_output=True, text=True,
    )
    if result.returncode != 0:
        raise RuntimeError(f"ffmpeg re-encode failed: {result.stderr}")


@dataclass
class IngestResult:
    """Result of ingesting a single video file."""

    source_video_id: uuid.UUID
    asset_ids: list[uuid.UUID] = field(default_factory=list)
    scene_count: int = 0
    skipped: bool = False


class AssetIngestor:
    """Ingest video files: copy originals, split scenes, embed, store in database."""

    def __init__(
        self,
        db: AssetDatabase,
        embedding_service: EmbeddingService,
        assets_dir: Path | str,
    ) -> None:
        self.db = db
        self.embedding_service = embedding_service
        self.assets_dir = Path(assets_dir)
        self.originals_dir = self.assets_dir / "originals"
        self.scenes_dir = self.assets_dir / "scenes"
        self.originals_dir.mkdir(parents=True, exist_ok=True)
        self.scenes_dir.mkdir(parents=True, exist_ok=True)
