"""Stage2Pipeline: full creative pipeline orchestrator.

Takes a CreativeBrief, processes it through BriefProcessor → AssetSelector → Stage1Pipeline,
and returns a Stage2RenderResult with cost tracking and asset traceability.
"""
from __future__ import annotations

import logging
import subprocess
from dataclasses import dataclass
from pathlib import Path

from src.assets.database import AssetDatabase
from src.assets.embeddings import EmbeddingService
from src.config import settings
from src.pipeline.asset_selector import AssetSelector, SegmentAssets
from src.pipeline.brief_processor import BriefProcessor, SegmentType
from src.pipeline.stage1 import Stage1Pipeline

logger = logging.getLogger(__name__)


@dataclass
class SelectedAssetInfo:
    """Traceability info for a single selected asset."""
    asset_id: str
    source_video_id: str
    filename: str


@dataclass
class SegmentBreakdown:
    """Per-segment summary in the render result."""
    segment_type: SegmentType
    duration: float
    asset_count: int
    avg_content_score: float
    avg_style_score: float


@dataclass
class Stage2RenderResult:
    """Output of Stage2Pipeline.render()."""
    output_path: Path
    duration: float
    render_time_seconds: float

    brief_processing_cost: float
    voiceover_cost: float
    total_cost: float

    selected_assets: list[SelectedAssetInfo]
    style_coherence_score: float

    segment_breakdown: list[SegmentBreakdown]


class Stage2Pipeline:
    """Full creative pipeline: CreativeBrief → finished video."""

    def __init__(
        self,
        database: AssetDatabase | None = None,
        embedding_service: EmbeddingService | None = None,
        brief_processor: BriefProcessor | None = None,
        asset_selector: AssetSelector | None = None,
    ) -> None:
        self.database = database or AssetDatabase(settings.database_url)
        self.embedding_service = embedding_service or EmbeddingService()
        self.brief_processor = brief_processor or BriefProcessor()
        self.asset_selector = asset_selector or AssetSelector()
        self.stage1 = Stage1Pipeline()

    def _prepare_clips(
        self,
        segment_assets_list: list[SegmentAssets],
        temp_dir: Path,
    ) -> list[Path]:
        """Collect and trim clips for all segments, return flat list in order."""
        all_clips: list[Path] = []

        for seg_idx, sa in enumerate(segment_assets_list):
            if not sa.needs_trimming:
                for asset in sa.assets:
                    clip_path = Path(asset.file_path)
                    if not clip_path.exists():
                        raise FileNotFoundError(
                            f"Clip missing: {clip_path} (asset {asset.id})"
                        )
                    all_clips.append(clip_path)
                continue

            # Trimming needed — work with a mutable copy of assets
            assets = list(sa.assets)
            overshoot = sa.total_duration - sa.segment.target_duration

            # Drop clips from end while overshoot >= last clip duration
            while len(assets) > 1 and overshoot >= (assets[-1].duration_seconds or 0.0):
                overshoot -= assets[-1].duration_seconds or 0.0
                assets.pop()

            # Add untrimmed clips
            for asset in assets[:-1]:
                clip_path = Path(asset.file_path)
                if not clip_path.exists():
                    raise FileNotFoundError(
                        f"Clip missing: {clip_path} (asset {asset.id})"
                    )
                all_clips.append(clip_path)

            # Trim the last clip
            last = assets[-1]
            last_path = Path(last.file_path)
            if not last_path.exists():
                raise FileNotFoundError(
                    f"Clip missing: {last_path} (asset {last.id})"
                )

            if overshoot > 0:
                trimmed_dur = (last.duration_seconds or 0.0) - overshoot
                trimmed_path = temp_dir / f"seg{seg_idx}_trimmed_{last.filename}"
                result = subprocess.run(
                    [
                        "ffmpeg", "-y",
                        "-i", str(last_path),
                        "-t", f"{trimmed_dur:.3f}",
                        "-c", "copy",
                        str(trimmed_path),
                    ],
                    capture_output=True, text=True,
                )
                if result.returncode != 0:
                    raise RuntimeError(
                        f"ffmpeg trim failed for {last_path}: {result.stderr}"
                    )
                all_clips.append(trimmed_path)
            else:
                all_clips.append(last_path)

        return all_clips
