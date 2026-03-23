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

    def _score_candidate(
        self,
        asset: AssetRecord,
        query_embeddings: list[np.ndarray],
        style_anchor: np.ndarray | None,
        style_consistency: float,
        segment_target_duration: float,
        selected_asset_ids: set[UUID],
    ) -> float:
        """Score a candidate asset with composite formula."""
        content_weight = (1 - style_consistency) * self.content_style_budget
        style_weight = style_consistency * self.content_style_budget

        content_score = max(
            float(np.dot(q, asset.content_embedding)) for q in query_embeddings
        )

        if style_anchor is not None and asset.style_embedding is not None:
            style_score = float(np.dot(style_anchor, asset.style_embedding))
        else:
            style_score = 0.0

        dur = asset.duration_seconds or 0.0
        if segment_target_duration > 0:
            duration_fit = max(
                0.0, 1.0 - abs(dur - segment_target_duration) / segment_target_duration
            )
        else:
            duration_fit = 0.0

        variety_score = -0.3 if asset.id in selected_asset_ids else 0.0

        return (
            content_weight * content_score
            + style_weight * style_score
            + self.duration_weight * duration_fit
            + self.variety_weight * variety_score
        )
