"""AssetSelector: matches video clips to script segments via embedding similarity."""
from __future__ import annotations

import logging
from dataclasses import dataclass, field
from pathlib import Path
from uuid import UUID

import numpy as np

from src.assets.database import AssetDatabase, AssetRecord
from src.assets.embeddings import EmbeddingService
from src.pipeline.brief_processor import ScriptSegment, StyleConfig

logger = logging.getLogger(__name__)


@dataclass
class SegmentAssets:
    """Selected assets for one script segment."""
    segment: ScriptSegment
    assets: list[AssetRecord]
    total_duration: float
    needs_trimming: bool
    avg_content_score: float
    avg_style_score: float


@dataclass
class SelectionResult:
    """Output of AssetSelector.select()."""
    segment_assets: list[SegmentAssets]
    style_anchor_asset_id: UUID | None
    style_coherence_score: float
    anchor_mode: str
    reference_path: Path | None = None


class AssetSelector:
    """Matches video clips from the asset database to script segments."""

    def __init__(
        self,
        candidates_per_query: int = 10,
        content_style_budget: float = 0.8,
        duration_weight: float = 0.1,
        variety_weight: float = 0.1,
    ) -> None:
        self.candidates_per_query = candidates_per_query
        self.content_style_budget = content_style_budget
        self.duration_weight = duration_weight
        self.variety_weight = variety_weight
