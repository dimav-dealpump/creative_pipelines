"""Stage2Pipeline: full creative pipeline orchestrator.

Takes a CreativeBrief, processes it through BriefProcessor → AssetSelector → Stage1Pipeline,
and returns a Stage2RenderResult with cost tracking and asset traceability.
"""
from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path

from src.assets.database import AssetDatabase
from src.assets.embeddings import EmbeddingService
from src.config import settings
from src.pipeline.asset_selector import AssetSelector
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
