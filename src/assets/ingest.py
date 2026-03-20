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
