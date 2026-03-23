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

    def _compute_coherence(self, assets: list[AssetRecord]) -> float:
        """Compute mean pairwise style similarity across all assets."""
        style_vecs = [
            a.style_embedding for a in assets
            if a.style_embedding is not None
        ]
        if len(style_vecs) <= 1:
            return 1.0

        similarities = []
        for i in range(len(style_vecs)):
            for j in range(i + 1, len(style_vecs)):
                similarities.append(float(np.dot(style_vecs[i], style_vecs[j])))

        return sum(similarities) / len(similarities) if similarities else 1.0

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

    def _select_for_segment(
        self,
        segment: ScriptSegment,
        database: AssetDatabase,
        embedding_service: EmbeddingService,
        style_anchor: np.ndarray | None,
        style_consistency: float,
        selected_asset_ids: set[UUID],
        candidates_per_query: int,
    ) -> SegmentAssets:
        """Select assets for a single segment, filling target duration."""
        query_embeddings = [
            embedding_service.embed_text(q) for q in segment.visual_search_queries
        ]
        candidates: dict[UUID, AssetRecord] = {}
        for q_emb in query_embeddings:
            results = database.search_by_content(
                embedding=q_emb, limit=candidates_per_query * 3
            )
            for asset in results:
                if asset.id is not None and asset.id not in candidates:
                    candidates[asset.id] = asset

        valid: list[AssetRecord] = []
        for asset in candidates.values():
            if asset.content_embedding is None:
                logger.warning("Skipping asset %s: missing content_embedding", asset.id)
                continue
            valid.append(asset)

        if not valid:
            raise ValueError(
                f"No assets found for segment '{segment.segment_text[:50]}'"
            )

        scored = [
            (self._score_candidate(
                asset=a, query_embeddings=query_embeddings, style_anchor=style_anchor,
                style_consistency=style_consistency,
                segment_target_duration=segment.target_duration,
                selected_asset_ids=selected_asset_ids,
            ), a)
            for a in valid
        ]
        scored.sort(key=lambda x: x[0], reverse=True)

        picked: list[tuple[float, AssetRecord]] = []
        total_dur = 0.0
        used_in_segment: set[UUID] = set()
        for score, asset in scored:
            if asset.id in used_in_segment:
                continue
            picked.append((score, asset))
            used_in_segment.add(asset.id)
            total_dur += asset.duration_seconds or 0.0
            if total_dur >= segment.target_duration:
                break

        assets = [a for _, a in picked]
        content_scores = []
        style_scores = []
        for score, asset in picked:
            cs = max(float(np.dot(q, asset.content_embedding)) for q in query_embeddings)
            content_scores.append(cs)
            if style_anchor is not None and asset.style_embedding is not None:
                style_scores.append(float(np.dot(style_anchor, asset.style_embedding)))
            else:
                style_scores.append(0.0)

        return SegmentAssets(
            segment=segment,
            assets=assets,
            total_duration=total_dur,
            needs_trimming=total_dur > segment.target_duration,
            avg_content_score=sum(content_scores) / len(content_scores) if content_scores else 0.0,
            avg_style_score=sum(style_scores) / len(style_scores) if style_scores else 0.0,
        )
