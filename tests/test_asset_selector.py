"""Tests for AssetSelector and related dataclasses."""
import uuid
from unittest.mock import MagicMock

import numpy as np
import pytest

from src.pipeline.asset_selector import (
    AssetSelector,
    SegmentAssets,
    SelectionResult,
)
from src.pipeline.brief_processor import ScriptSegment


def _make_segment(**overrides) -> ScriptSegment:
    defaults = dict(
        segment_text="Test segment",
        segment_type="body",
        target_duration=10.0,
        visual_search_queries=["person walking in park", "outdoor scene"],
        visual_style_hint="warm tones",
    )
    defaults.update(overrides)
    return ScriptSegment(**defaults)


def _make_asset_record(**overrides):
    """Create a mock AssetRecord with required fields."""
    from src.assets.database import AssetRecord

    defaults = dict(
        file_path="/assets/clip.mp4",
        filename="clip.mp4",
        id=uuid.uuid4(),
        duration_seconds=3.0,
        content_embedding=np.random.randn(1152).astype(np.float32),
        style_embedding=np.random.randn(149).astype(np.float32),
    )
    defaults.update(overrides)
    # L2-normalize embeddings
    for key in ("content_embedding", "style_embedding"):
        if defaults[key] is not None:
            vec = defaults[key]
            norm = np.linalg.norm(vec)
            if norm > 0:
                defaults[key] = vec / norm
    return AssetRecord(**defaults)


class TestSegmentAssets:
    def test_fields_populated(self):
        segment = _make_segment()
        asset = _make_asset_record()
        sa = SegmentAssets(
            segment=segment,
            assets=[asset],
            total_duration=3.0,
            needs_trimming=False,
            avg_content_score=0.8,
            avg_style_score=0.7,
        )
        assert sa.segment is segment
        assert sa.assets == [asset]
        assert sa.total_duration == 3.0
        assert sa.needs_trimming is False
        assert sa.avg_content_score == 0.8
        assert sa.avg_style_score == 0.7


class TestSelectionResult:
    def test_fields_populated(self):
        anchor_id = uuid.uuid4()
        result = SelectionResult(
            segment_assets=[],
            style_anchor_asset_id=anchor_id,
            style_coherence_score=0.85,
            anchor_mode="first_clip",
        )
        assert result.style_anchor_asset_id == anchor_id
        assert result.style_coherence_score == 0.85
        assert result.anchor_mode == "first_clip"

    def test_none_anchor_reference_clip(self):
        from pathlib import Path
        ref = Path("/ref/style.mp4")
        result = SelectionResult(
            segment_assets=[],
            style_anchor_asset_id=None,
            style_coherence_score=0.0,
            anchor_mode="reference_clip",
            reference_path=ref,
        )
        assert result.style_anchor_asset_id is None
        assert result.reference_path == ref

    def test_none_anchor_average(self):
        result = SelectionResult(
            segment_assets=[],
            style_anchor_asset_id=None,
            style_coherence_score=0.0,
            anchor_mode="average",
        )
        assert result.style_anchor_asset_id is None
        assert result.reference_path is None


class TestAssetSelectorInit:
    def test_default_hyperparameters(self):
        selector = AssetSelector()
        assert selector.candidates_per_query == 10
        assert selector.content_style_budget == 0.8
        assert selector.duration_weight == 0.1
        assert selector.variety_weight == 0.1

    def test_custom_hyperparameters(self):
        selector = AssetSelector(
            candidates_per_query=20,
            content_style_budget=0.9,
            duration_weight=0.05,
            variety_weight=0.05,
        )
        assert selector.candidates_per_query == 20
        assert selector.content_style_budget == 0.9
