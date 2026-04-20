"""Tests for AssetSelector and related dataclasses."""
import uuid
from pathlib import Path
from unittest.mock import MagicMock, patch

import numpy as np
import pytest

from src.pipeline.asset_selector import (
    AssetSelector,
    MIN_TAG_CANDIDATES,
    SegmentAssets,
    SelectionResult,
)
from src.pipeline.brief_processor import ScriptSegment, StyleConfig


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

    def test_clip_duration_overrides_defaults_empty(self):
        """clip_duration_overrides defaults to empty list."""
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
        assert sa.clip_duration_overrides == []

    def test_clip_trim_specs_defaults_empty(self):
        """clip_trim_specs defaults to empty list."""
        from src.pipeline.asset_selector import TrimSpec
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
        assert sa.clip_trim_specs == []

    def test_clip_trim_specs_stores_trim_specs(self):
        from src.pipeline.asset_selector import TrimSpec
        segment = _make_segment()
        asset = _make_asset_record()
        spec = TrimSpec(start_sec=0.5, duration_sec=1.0, anchor_keyframe_ts=1.0)
        sa = SegmentAssets(
            segment=segment,
            assets=[asset],
            total_duration=1.0,
            needs_trimming=False,
            avg_content_score=0.8,
            avg_style_score=0.7,
            clip_trim_specs=[spec],
        )
        assert sa.clip_trim_specs == [spec]
        assert sa.clip_trim_specs[0].start_sec == 0.5
        assert sa.clip_trim_specs[0].duration_sec == 1.0
        assert sa.clip_trim_specs[0].anchor_keyframe_ts == 1.0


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



class TestScoreCandidate:
    def _make_selector(self, **kwargs):
        return AssetSelector(**kwargs)

    def test_content_only_no_style_anchor(self):
        """With no style anchor, score is purely content + duration."""
        selector = self._make_selector()
        content_emb = np.zeros(1152, dtype=np.float32)
        content_emb[0] = 1.0
        asset = _make_asset_record(content_embedding=content_emb, duration_seconds=10.0)

        query_emb = np.zeros(1152, dtype=np.float32)
        query_emb[0] = 1.0

        score, _ = selector._score_candidate(
            asset=asset, query_embeddings=[query_emb], style_anchor=None,
            style_consistency=0.4, segment_target_duration=10.0, selected_asset_ids=set(),
        )
        # content_weight = 0.6 * 0.8 = 0.48, content_score = 1.0
        # style_weight = 0.4 * 0.8 = 0.32, style_score = 0.0 (no anchor)
        # duration_fit = 1.0, duration_weight = 0.1
        # variety = 0.0, variety_weight = 0.1
        # total = 0.48 + 0.0 + 0.1 + 0.0 = 0.58
        assert abs(score - 0.58) < 0.01

    def test_style_consistency_shifts_ranking(self):
        """Higher style_consistency should favor style-close candidates."""
        selector = self._make_selector()
        content_a = np.zeros(1152, dtype=np.float32)
        content_a[0] = 1.0
        style_a = np.zeros(149, dtype=np.float32)
        style_a[1] = 1.0
        asset_a = _make_asset_record(content_embedding=content_a, style_embedding=style_a, duration_seconds=5.0)

        content_b = np.zeros(1152, dtype=np.float32)
        content_b[1] = 1.0
        style_b = np.zeros(149, dtype=np.float32)
        style_b[0] = 1.0
        asset_b = _make_asset_record(content_embedding=content_b, style_embedding=style_b, duration_seconds=5.0)

        query = np.zeros(1152, dtype=np.float32)
        query[0] = 1.0
        style_anchor = np.zeros(149, dtype=np.float32)
        style_anchor[0] = 1.0

        score_a_low, _ = selector._score_candidate(asset_a, [query], style_anchor, 0.2, 5.0, set())
        score_b_low, _ = selector._score_candidate(asset_b, [query], style_anchor, 0.2, 5.0, set())
        assert score_a_low > score_b_low  # content wins at low consistency

        score_a_high, _ = selector._score_candidate(asset_a, [query], style_anchor, 0.8, 5.0, set())
        score_b_high, _ = selector._score_candidate(asset_b, [query], style_anchor, 0.8, 5.0, set())
        assert score_b_high > score_a_high  # style wins at high consistency

    def test_duration_fit(self):
        """Closer duration to target scores higher."""
        selector = self._make_selector()
        query = np.zeros(1152, dtype=np.float32)
        query[0] = 1.0
        asset_close = _make_asset_record(duration_seconds=9.0)
        asset_close.content_embedding = query.copy()
        asset_far = _make_asset_record(duration_seconds=2.0)
        asset_far.content_embedding = query.copy()
        score_close, _ = selector._score_candidate(asset_close, [query], None, 0.0, 10.0, set())
        score_far, _ = selector._score_candidate(asset_far, [query], None, 0.0, 10.0, set())
        assert score_close > score_far

    def test_variety_penalty(self):
        """Already-selected assets get penalized."""
        selector = self._make_selector()
        query = np.zeros(1152, dtype=np.float32)
        query[0] = 1.0
        asset_id = uuid.uuid4()
        asset = _make_asset_record(id=asset_id, duration_seconds=5.0)
        asset.content_embedding = query.copy()
        score_fresh, _ = selector._score_candidate(asset, [query], None, 0.0, 5.0, set())
        score_reused, _ = selector._score_candidate(asset, [query], None, 0.0, 5.0, {asset_id})
        assert score_fresh > score_reused

    def test_zero_style_consistency(self):
        """style_consistency=0 means zero style weight."""
        selector = self._make_selector()
        query = np.zeros(1152, dtype=np.float32)
        query[0] = 1.0
        style_anchor = np.zeros(149, dtype=np.float32)
        style_anchor[0] = 1.0
        asset = _make_asset_record(duration_seconds=5.0)
        asset.content_embedding = np.zeros(1152, dtype=np.float32)
        asset.content_embedding[1] = 1.0
        asset.style_embedding = style_anchor.copy()
        score, _ = selector._score_candidate(asset, [query], style_anchor, 0.0, 5.0, set())
        # content_weight=0.8, content_score=0, style_weight=0, duration_fit=1.0*0.1
        assert abs(score - 0.1) < 0.01

    def test_full_style_consistency(self):
        """style_consistency=1.0 means zero content weight."""
        selector = self._make_selector()
        query = np.zeros(1152, dtype=np.float32)
        query[0] = 1.0
        style_anchor = np.zeros(149, dtype=np.float32)
        style_anchor[0] = 1.0
        asset = _make_asset_record(duration_seconds=5.0)
        asset.content_embedding = query.copy()
        asset.style_embedding = np.zeros(149, dtype=np.float32)
        asset.style_embedding[1] = 1.0
        score, _ = selector._score_candidate(asset, [query], style_anchor, 1.0, 5.0, set())
        # content_weight=0, style_weight=0.8, style_score=0, duration_fit=1.0*0.1
        assert abs(score - 0.1) < 0.01


def _mock_db_returning(assets: list):
    """Create a mock AssetDatabase that returns given assets for search_by_content."""
    db = MagicMock()
    db.search_by_content.return_value = assets
    db.get_keyframes_for_assets.return_value = {}
    return db


def _mock_embedding_service():
    """Create a mock EmbeddingService that returns unit vectors."""
    svc = MagicMock()
    vec = np.zeros(1152, dtype=np.float32)
    vec[0] = 1.0
    svc.embed_text.return_value = vec
    return svc


class TestSelectForSegment:
    def test_single_asset_covers_duration(self):
        """One asset longer than target — selected, needs_trimming=True."""
        selector = AssetSelector()
        segment = _make_segment(target_duration=3.0)
        asset = _make_asset_record(duration_seconds=5.0, filename="long.mp4")
        asset.content_embedding = np.zeros(1152, dtype=np.float32)
        asset.content_embedding[0] = 1.0

        db = _mock_db_returning([asset])
        svc = _mock_embedding_service()

        sa = selector._select_for_segment(
            segment=segment, database=db, embedding_service=svc,
            style_anchor=None, style_consistency=0.4,
            selected_asset_ids=set(), candidates_per_query=10,
        )
        assert len(sa.assets) == 1
        assert sa.needs_trimming is True
        assert sa.total_duration == 5.0

    def test_multiple_short_assets_fill_duration(self):
        """Multiple short clips fill the target duration."""
        selector = AssetSelector()
        segment = _make_segment(target_duration=10.0)
        content_emb = np.zeros(1152, dtype=np.float32)
        content_emb[0] = 1.0
        assets = []
        for i in range(5):
            a = _make_asset_record(id=uuid.uuid4(), duration_seconds=3.0, filename=f"clip_{i}.mp4")
            a.content_embedding = content_emb.copy()
            assets.append(a)
        db = _mock_db_returning(assets)
        svc = _mock_embedding_service()

        sa = selector._select_for_segment(
            segment=segment, database=db, embedding_service=svc,
            style_anchor=None, style_consistency=0.0,
            selected_asset_ids=set(), candidates_per_query=10,
        )
        assert len(sa.assets) >= 3
        assert sa.total_duration >= 10.0

    def test_no_candidates_raises(self):
        """Empty DB results raises ValueError."""
        selector = AssetSelector()
        segment = _make_segment()
        db = _mock_db_returning([])
        svc = _mock_embedding_service()

        with pytest.raises(ValueError, match="No assets found"):
            selector._select_for_segment(
                segment=segment, database=db, embedding_service=svc,
                style_anchor=None, style_consistency=0.0,
                selected_asset_ids=set(), candidates_per_query=10,
            )

    def test_assets_missing_embeddings_skipped(self, caplog):
        """Assets without content_embedding are skipped with warning."""
        import logging
        selector = AssetSelector()
        segment = _make_segment(target_duration=3.0)

        good_asset = _make_asset_record(duration_seconds=3.0, filename="good.mp4")
        good_asset.content_embedding = np.zeros(1152, dtype=np.float32)
        good_asset.content_embedding[0] = 1.0

        bad_asset = _make_asset_record(id=uuid.uuid4(), duration_seconds=3.0, filename="bad.mp4", content_embedding=None)

        db = _mock_db_returning([bad_asset, good_asset])
        svc = _mock_embedding_service()

        with caplog.at_level(logging.WARNING):
            sa = selector._select_for_segment(
                segment=segment, database=db, embedding_service=svc,
                style_anchor=None, style_consistency=0.0,
                selected_asset_ids=set(), candidates_per_query=10,
            )

        assert len(sa.assets) == 1
        assert sa.assets[0].filename == "good.mp4"
        assert "missing" in caplog.text.lower() or "skipping" in caplog.text.lower()


class TestStyleCoherence:
    def test_single_asset_returns_one(self):
        selector = AssetSelector()
        style = np.zeros(149, dtype=np.float32)
        style[0] = 1.0
        asset = _make_asset_record(style_embedding=style)
        assert selector._compute_coherence([asset]) == 1.0

    def test_identical_embeddings_return_one(self):
        selector = AssetSelector()
        style = np.zeros(149, dtype=np.float32)
        style[0] = 1.0
        assets = [_make_asset_record(style_embedding=style.copy()) for _ in range(3)]
        score = selector._compute_coherence(assets)
        assert abs(score - 1.0) < 0.01

    def test_mixed_embeddings(self):
        selector = AssetSelector()
        s1 = np.zeros(149, dtype=np.float32)
        s1[0] = 1.0
        s2 = np.zeros(149, dtype=np.float32)
        s2[1] = 1.0
        a1 = _make_asset_record(style_embedding=s1)
        a2 = _make_asset_record(style_embedding=s2)
        score = selector._compute_coherence([a1, a2])
        assert abs(score - 0.0) < 0.01

    def test_empty_list_returns_one(self):
        selector = AssetSelector()
        assert selector._compute_coherence([]) == 1.0


def _setup_select_mocks(assets_by_segment=None, num_assets=3):
    """Set up DB and embedding service mocks for select() tests."""
    if assets_by_segment is None:
        content_emb = np.zeros(1152, dtype=np.float32)
        content_emb[0] = 1.0
        style_emb = np.zeros(149, dtype=np.float32)
        style_emb[0] = 1.0
        assets_by_segment = []
        for i in range(num_assets):
            a = _make_asset_record(id=uuid.uuid4(), filename=f"clip_{i}.mp4", duration_seconds=5.0)
            a.content_embedding = content_emb.copy()
            a.style_embedding = style_emb.copy()
            assets_by_segment.append(a)

    db = MagicMock()
    db.search_by_content.return_value = assets_by_segment
    db.get_keyframes_for_assets.return_value = {}
    svc = MagicMock()
    text_emb = np.zeros(1152, dtype=np.float32)
    text_emb[0] = 1.0
    svc.embed_text.return_value = text_emb
    return db, svc


class TestSelectFirstClipMode:
    def test_hook_asset_becomes_style_anchor(self):
        db, svc = _setup_select_mocks()
        selector = AssetSelector()
        segments = [
            _make_segment(segment_type="hook", target_duration=3.0),
            _make_segment(segment_type="body", target_duration=20.0),
            _make_segment(segment_type="cta", target_duration=5.0),
        ]
        style_config = StyleConfig(consistency=0.4, anchor_mode="first_clip", reference_path=None)
        result = selector.select(segments, style_config, db, svc)
        assert result.style_anchor_asset_id is not None
        assert len(result.segment_assets) == 3
        hook_assets = result.segment_assets[0].assets
        assert result.style_anchor_asset_id == hook_assets[0].id


class TestSelectReferenceClipMode:
    def test_reference_clip_uses_provided_path(self):
        db, svc = _setup_select_mocks()
        ref_style = np.zeros(149, dtype=np.float32)
        ref_style[0] = 1.0
        svc.compute_style_vector.return_value = ref_style
        selector = AssetSelector()
        segments = [_make_segment(segment_type="hook", target_duration=3.0)]
        ref_path = Path("/ref/style.mp4")
        style_config = StyleConfig(consistency=0.5, anchor_mode="reference_clip", reference_path=ref_path)
        with patch("src.pipeline.asset_selector.Path.exists", return_value=True):
            result = selector.select(segments, style_config, db, svc)
        svc.compute_style_vector.assert_called_once_with(ref_path)
        assert result.style_anchor_asset_id is None
        assert result.anchor_mode == "reference_clip"

    def test_reference_clip_none_path_raises(self):
        selector = AssetSelector()
        segments = [_make_segment()]
        style_config = StyleConfig(consistency=0.5, anchor_mode="reference_clip", reference_path=None)
        db, svc = _setup_select_mocks()
        with pytest.raises(ValueError, match="reference_path"):
            selector.select(segments, style_config, db, svc)

    def test_reference_clip_missing_file_raises(self):
        selector = AssetSelector()
        segments = [_make_segment()]
        style_config = StyleConfig(consistency=0.5, anchor_mode="reference_clip", reference_path=Path("/nonexistent/file.mp4"))
        db, svc = _setup_select_mocks()
        with pytest.raises(FileNotFoundError):
            selector.select(segments, style_config, db, svc)


class TestSelectAverageMode:
    def test_average_mode_reranks(self):
        db, svc = _setup_select_mocks()
        selector = AssetSelector()
        segments = [
            _make_segment(segment_type="hook", target_duration=3.0),
            _make_segment(segment_type="body", target_duration=5.0),
        ]
        style_config = StyleConfig(consistency=0.4, anchor_mode="average", reference_path=None)
        result = selector.select(segments, style_config, db, svc)
        assert result.style_anchor_asset_id is None
        assert result.anchor_mode == "average"
        assert len(result.segment_assets) == 2
        assert result.style_coherence_score >= 0.0


class TestSelectIntegration:
    def test_happy_path_three_segments(self):
        db, svc = _setup_select_mocks(num_assets=5)
        selector = AssetSelector()
        segments = [
            _make_segment(segment_type="hook", target_duration=3.0),
            _make_segment(segment_type="body", target_duration=20.0),
            _make_segment(segment_type="cta", target_duration=5.0),
        ]
        style_config = StyleConfig(consistency=0.4, anchor_mode="first_clip", reference_path=None)
        result = selector.select(segments, style_config, db, svc)
        assert len(result.segment_assets) == 3
        assert result.style_coherence_score >= 0.0
        for sa in result.segment_assets:
            assert len(sa.assets) >= 1
            assert sa.total_duration > 0

    def test_empty_segments_raises(self):
        selector = AssetSelector()
        db, svc = _setup_select_mocks()
        style_config = StyleConfig(consistency=0.4, anchor_mode="first_clip", reference_path=None)
        with pytest.raises(ValueError, match="segments"):
            selector.select([], style_config, db, svc)

    def test_candidates_per_query_override(self):
        db, svc = _setup_select_mocks()
        selector = AssetSelector(candidates_per_query=5)
        segments = [_make_segment(segment_type="hook", target_duration=3.0)]
        style_config = StyleConfig(consistency=0.0, anchor_mode="first_clip", reference_path=None)
        selector.select(segments, style_config, db, svc, candidates_per_query=20)
        # Check that the DB was called with the overridden limit
        for call in db.search_by_content.call_args_list:
            assert call.kwargs.get("limit", call[1].get("limit") if len(call[1]) > 1 else None) == 60


class TestPreview:
    def _make_result(self, coherence=0.75, anchor_mode="first_clip",
                     anchor_id=None, reuse=False, reference_path=None):
        """Build a SelectionResult for preview testing."""
        style = np.zeros(149, dtype=np.float32)
        style[0] = 1.0
        shared_id = uuid.uuid4()

        seg1 = _make_segment(segment_type="hook", target_duration=3.0)
        a1 = _make_asset_record(
            id=shared_id if reuse else uuid.uuid4(),
            filename="hook_clip.mp4", duration_seconds=3.2,
            style_embedding=style,
        )
        sa1 = SegmentAssets(
            segment=seg1, assets=[a1], total_duration=3.2,
            needs_trimming=True, avg_content_score=0.82, avg_style_score=0.75,
        )

        seg2 = _make_segment(segment_type="body", target_duration=20.0)
        a2 = _make_asset_record(
            id=shared_id if reuse else uuid.uuid4(),
            filename="body_clip.mp4", duration_seconds=20.0,
            style_embedding=style,
        )
        sa2 = SegmentAssets(
            segment=seg2, assets=[a2], total_duration=20.0,
            needs_trimming=False, avg_content_score=0.79, avg_style_score=0.71,
        )

        return SelectionResult(
            segment_assets=[sa1, sa2],
            style_anchor_asset_id=anchor_id if anchor_id is not None else (a1.id if anchor_mode == "first_clip" else None),
            style_coherence_score=coherence,
            anchor_mode=anchor_mode,
            reference_path=reference_path,
        )

    def test_preview_includes_segments(self):
        selector = AssetSelector()
        result = self._make_result()
        text = selector.preview(result)
        assert "hook" in text.lower()
        assert "body" in text.lower()
        assert "hook_clip.mp4" in text
        assert "body_clip.mp4" in text

    def test_preview_coherence_labels(self):
        selector = AssetSelector()
        for score, label in [(0.85, "excellent"), (0.75, "good"), (0.6, "mixed"), (0.3, "inconsistent")]:
            result = self._make_result(coherence=score)
            text = selector.preview(result)
            assert label in text.lower()

    def test_preview_reuse_warning(self):
        selector = AssetSelector()
        result = self._make_result(reuse=True)
        text = selector.preview(result)
        assert "reuse" in text.lower() or "reused" in text.lower()

    def test_preview_needs_trimming(self):
        selector = AssetSelector()
        result = self._make_result()
        text = selector.preview(result)
        assert "trimming" in text.lower() or "trim" in text.lower()

    def test_preview_reference_clip_mode(self):
        selector = AssetSelector()
        ref = Path("/ref/style.mp4")
        result = self._make_result(anchor_mode="reference_clip", reference_path=ref)
        text = selector.preview(result)
        assert "reference_clip" in text
        assert str(ref) in text

    def test_preview_average_mode(self):
        selector = AssetSelector()
        result = self._make_result(anchor_mode="average")
        text = selector.preview(result)
        assert "average" in text
        assert "computed mean" in text.lower()


class TestEdgeCases:
    def test_weights_must_sum_to_one(self):
        """I5: Invalid weight sum raises ValueError."""
        with pytest.raises(ValueError, match="Weights must sum to 1.0"):
            AssetSelector(content_style_budget=0.9, duration_weight=0.5, variety_weight=0.5)

    def test_score_candidate_none_content_embedding(self):
        """I2: _score_candidate returns 0.0 for None content_embedding."""
        selector = AssetSelector()
        asset = _make_asset_record(content_embedding=None)
        query = np.zeros(1152, dtype=np.float32)
        query[0] = 1.0
        score, _ = selector._score_candidate(asset, [query], None, 0.0, 5.0, set())
        assert score == 0.0

    def test_score_candidate_empty_queries(self):
        """I4: _score_candidate returns 0.0 for empty query list."""
        selector = AssetSelector()
        asset = _make_asset_record()
        score, _ = selector._score_candidate(asset, [], None, 0.0, 5.0, set())
        assert score == 0.0

    def test_select_for_segment_empty_queries_raises(self):
        """I4: Empty visual_search_queries raises ValueError."""
        selector = AssetSelector()
        segment = _make_segment(visual_search_queries=[])
        db = _mock_db_returning([])
        svc = _mock_embedding_service()
        with pytest.raises(ValueError, match="no visual_search_queries"):
            selector._select_for_segment(
                segment=segment, database=db, embedding_service=svc,
                style_anchor=None, style_consistency=0.0,
                selected_asset_ids=set(), candidates_per_query=10,
            )

    def test_first_clip_hook_missing_style_embedding(self, caplog):
        """I1: Hook asset without style_embedding logs warning, proceeds without anchor."""
        import logging
        content_emb = np.zeros(1152, dtype=np.float32)
        content_emb[0] = 1.0
        asset = _make_asset_record(
            id=uuid.uuid4(), filename="no_style.mp4",
            duration_seconds=5.0, style_embedding=None,
        )
        asset.content_embedding = content_emb.copy()

        db = _mock_db_returning([asset])
        svc = _mock_embedding_service()

        selector = AssetSelector()
        segments = [_make_segment(segment_type="hook", target_duration=3.0)]
        style_config = StyleConfig(consistency=0.4, anchor_mode="first_clip", reference_path=None)

        with caplog.at_level(logging.WARNING):
            result = selector.select(segments, style_config, db, svc)

        assert result.style_anchor_asset_id is None
        assert "style_embedding" in caplog.text.lower() or "style anchor" in caplog.text.lower()

    def test_coherence_clamped(self):
        """I6: Coherence score is clamped to [0, 1]."""
        selector = AssetSelector()
        # Create assets with non-normalized embeddings that would produce > 1.0 dot product
        a1 = _make_asset_record()
        a2 = _make_asset_record()
        # Force non-normalized vectors (bypass the helper)
        a1.style_embedding = np.ones(149, dtype=np.float32) * 10.0
        a2.style_embedding = np.ones(149, dtype=np.float32) * 10.0
        score = selector._compute_coherence([a1, a2])
        assert 0.0 <= score <= 1.0

    def test_underfilled_duration(self):
        """M7: When candidates can't fill target, total_duration < target and needs_trimming=False."""
        selector = AssetSelector()
        segment = _make_segment(target_duration=100.0)
        content_emb = np.zeros(1152, dtype=np.float32)
        content_emb[0] = 1.0
        asset = _make_asset_record(id=uuid.uuid4(), duration_seconds=3.0, filename="short.mp4")
        asset.content_embedding = content_emb.copy()

        db = _mock_db_returning([asset])
        svc = _mock_embedding_service()

        sa = selector._select_for_segment(
            segment=segment, database=db, embedding_service=svc,
            style_anchor=None, style_consistency=0.0,
            selected_asset_ids=set(), candidates_per_query=10,
        )
        assert sa.total_duration < 100.0
        assert sa.needs_trimming is False

    def test_per_asset_scores_stored(self):
        """C2: SegmentAssets stores per-asset content and style scores."""
        selector = AssetSelector()
        segment = _make_segment(target_duration=10.0)

        content_emb = np.zeros(1152, dtype=np.float32)
        content_emb[0] = 1.0
        assets = []
        for i in range(3):
            a = _make_asset_record(id=uuid.uuid4(), duration_seconds=4.0, filename=f"clip_{i}.mp4")
            a.content_embedding = content_emb.copy()
            assets.append(a)

        db = _mock_db_returning(assets)
        svc = _mock_embedding_service()

        sa = selector._select_for_segment(
            segment=segment, database=db, embedding_service=svc,
            style_anchor=None, style_consistency=0.0,
            selected_asset_ids=set(), candidates_per_query=10,
        )
        assert len(sa.per_asset_content_scores) == len(sa.assets)
        assert len(sa.per_asset_style_scores) == len(sa.assets)


    def test_unknown_anchor_mode_raises(self):
        """M3: Unknown anchor_mode raises ValueError."""
        selector = AssetSelector()
        db, svc = _setup_select_mocks()
        segments = [_make_segment()]
        style_config = StyleConfig(consistency=0.4, anchor_mode="first_clip", reference_path=None)
        # Manually override anchor_mode after construction to bypass CreativeBrief validation
        style_config.anchor_mode = "unknown_mode"
        with pytest.raises(ValueError, match="Unknown anchor_mode"):
            selector.select(segments, style_config, db, svc)

    def test_first_clip_no_hook_segment_uses_first(self):
        """M2: first_clip mode with no hook segment falls back to first segment."""
        db, svc = _setup_select_mocks()
        selector = AssetSelector()
        segments = [
            _make_segment(segment_type="body", target_duration=10.0),
            _make_segment(segment_type="cta", target_duration=5.0),
        ]
        style_config = StyleConfig(consistency=0.4, anchor_mode="first_clip", reference_path=None)
        result = selector.select(segments, style_config, db, svc)
        assert len(result.segment_assets) == 2
        # First segment's top asset should be the anchor
        assert result.style_anchor_asset_id == result.segment_assets[0].assets[0].id


class TestTagFiltering:
    def test_tags_passed_to_search(self):
        """When tags are provided, search_by_content is called with filters."""
        selector = AssetSelector()
        segment = _make_segment(target_duration=3.0)
        asset = _make_asset_record(duration_seconds=5.0)
        asset.content_embedding = np.zeros(1152, dtype=np.float32)
        asset.content_embedding[0] = 1.0

        db = MagicMock()
        db.search_by_content.return_value = [asset]
        db.get_keyframes_for_assets.return_value = {}
        svc = _mock_embedding_service()

        selector._select_for_segment(
            segment=segment, database=db, embedding_service=svc,
            style_anchor=None, style_consistency=0.0,
            selected_asset_ids=set(), candidates_per_query=10,
            tags=["fashion", "beauty"],
        )
        first_call = db.search_by_content.call_args_list[0]
        assert first_call.kwargs.get("filters") == {"tags": ["fashion", "beauty"], "max_duration": 5.0}

    def test_no_tags_no_filter(self):
        """When no tags, search_by_content is called with only max_duration filter."""
        selector = AssetSelector()
        segment = _make_segment(target_duration=3.0)
        asset = _make_asset_record(duration_seconds=5.0)
        asset.content_embedding = np.zeros(1152, dtype=np.float32)
        asset.content_embedding[0] = 1.0

        db = MagicMock()
        db.search_by_content.return_value = [asset]
        db.get_keyframes_for_assets.return_value = {}
        svc = _mock_embedding_service()

        selector._select_for_segment(
            segment=segment, database=db, embedding_service=svc,
            style_anchor=None, style_consistency=0.0,
            selected_asset_ids=set(), candidates_per_query=10,
            tags=[],
        )
        first_call = db.search_by_content.call_args_list[0]
        assert first_call.kwargs.get("filters") == {"max_duration": 5.0}

    def test_fallback_when_too_few_filtered_results(self, caplog):
        """When filtered search returns < MIN_TAG_CANDIDATES, falls back to unfiltered."""
        import logging
        selector = AssetSelector()
        segment = _make_segment(target_duration=3.0)

        good_asset = _make_asset_record(duration_seconds=5.0, filename="good.mp4")
        good_asset.content_embedding = np.zeros(1152, dtype=np.float32)
        good_asset.content_embedding[0] = 1.0

        db = MagicMock()
        def side_effect(**kwargs):
            filters = kwargs.get("filters") or {}
            if "tags" in filters:
                return []  # tag filter returns nothing
            return [good_asset]
        db.search_by_content.side_effect = side_effect
        db.get_keyframes_for_assets.return_value = {}
        svc = _mock_embedding_service()

        with caplog.at_level(logging.WARNING):
            sa = selector._select_for_segment(
                segment=segment, database=db, embedding_service=svc,
                style_anchor=None, style_consistency=0.0,
                selected_asset_ids=set(), candidates_per_query=10,
                tags=["nonexistent_tag"],
            )

        assert len(sa.assets) >= 1
        assert "tag filter" in caplog.text.lower() or "fallback" in caplog.text.lower() or "too few" in caplog.text.lower()

    def test_tags_work_in_select_first_clip_mode(self):
        """Tags flow through select() in first_clip mode."""
        db, svc = _setup_select_mocks(num_assets=15)
        selector = AssetSelector()
        segments = [
            _make_segment(segment_type="hook", target_duration=3.0),
            _make_segment(segment_type="body", target_duration=5.0),
        ]
        style_config = StyleConfig(consistency=0.4, anchor_mode="first_clip", reference_path=None, tags=["fashion"])
        result = selector.select(segments, style_config, db, svc)
        for call in db.search_by_content.call_args_list:
            assert call.kwargs.get("filters") == {"tags": ["fashion"], "max_duration": 5.0}

    def test_tags_work_in_select_reference_clip_mode(self):
        """Tags flow through select() in reference_clip mode."""
        db, svc = _setup_select_mocks(num_assets=15)
        ref_style = np.zeros(149, dtype=np.float32)
        ref_style[0] = 1.0
        svc.compute_style_vector.return_value = ref_style
        selector = AssetSelector()
        segments = [_make_segment(segment_type="hook", target_duration=3.0)]
        ref_path = Path("/ref/style.mp4")
        style_config = StyleConfig(consistency=0.5, anchor_mode="reference_clip", reference_path=ref_path, tags=["fashion"])
        with patch("src.pipeline.asset_selector.Path.exists", return_value=True):
            result = selector.select(segments, style_config, db, svc)
        for call in db.search_by_content.call_args_list:
            assert call.kwargs.get("filters") == {"tags": ["fashion"], "max_duration": 5.0}

    def test_tags_work_in_select_average_mode(self):
        """Tags flow through select() in average mode."""
        db, svc = _setup_select_mocks(num_assets=15)
        selector = AssetSelector()
        segments = [
            _make_segment(segment_type="hook", target_duration=3.0),
            _make_segment(segment_type="body", target_duration=5.0),
        ]
        style_config = StyleConfig(consistency=0.4, anchor_mode="average", reference_path=None, tags=["beauty"])
        result = selector.select(segments, style_config, db, svc)
        for call in db.search_by_content.call_args_list:
            assert call.kwargs.get("filters") == {"tags": ["beauty"], "max_duration": 5.0}

    def test_tags_default_empty_backward_compatible(self):
        """StyleConfig without tags works (backward compatible)."""
        db, svc = _setup_select_mocks()
        selector = AssetSelector()
        segments = [_make_segment(segment_type="hook", target_duration=3.0)]
        style_config = StyleConfig(consistency=0.4, anchor_mode="first_clip", reference_path=None)
        result = selector.select(segments, style_config, db, svc)
        assert len(result.segment_assets) == 1


class TestPipelineExports:
    def test_importable_from_pipeline(self):
        from src.pipeline import AssetSelector, SegmentAssets, SelectionResult
        assert AssetSelector is not None
        assert SegmentAssets is not None
        assert SelectionResult is not None


from src.assets.database import KeyframeRecord


def _make_keyframe(asset_id, frame_index, content_dir=0.0, style_dir=0.0):
    """Create a KeyframeRecord with deterministic embeddings."""
    content = np.random.randn(1152).astype(np.float32)
    content[0] += content_dir
    content = content / np.linalg.norm(content)
    style = np.random.randn(149).astype(np.float32)
    style[0] += style_dir
    style = style / np.linalg.norm(style)
    return KeyframeRecord(
        id=None,
        asset_id=asset_id,
        frame_index=frame_index,
        timestamp_sec=frame_index * 0.5,
        content_embedding=content,
        style_embedding=style,
    )


class TestKeyframeScoring:
    def test_keyframe_score_uses_max_across_frames(self):
        """With keyframes, content score is max(dot(q, kf)) across all keyframes."""
        selector = AssetSelector()
        asset = _make_asset_record()

        query_vec = np.random.randn(1152).astype(np.float32)
        query_vec = query_vec / np.linalg.norm(query_vec)

        keyframes = [_make_keyframe(asset.id, i) for i in range(3)]
        # Make frame 2 highly similar to query
        keyframes[2] = KeyframeRecord(
            id=None, asset_id=asset.id, frame_index=2,
            timestamp_sec=1.0,
            content_embedding=query_vec.copy(),
            style_embedding=keyframes[2].style_embedding,
        )

        score_with_kf, _ = selector._score_candidate(
            asset=asset, query_embeddings=[query_vec],
            style_anchor=None, style_consistency=0.0,
            segment_target_duration=5.0, selected_asset_ids=set(),
            keyframes=keyframes,
        )
        score_without_kf, _ = selector._score_candidate(
            asset=asset, query_embeddings=[query_vec],
            style_anchor=None, style_consistency=0.0,
            segment_target_duration=5.0, selected_asset_ids=set(),
            keyframes=None,
        )
        assert score_with_kf > score_without_kf

    def test_keyframe_style_uses_max(self):
        """With keyframes and style_anchor, style score is max across keyframe styles."""
        selector = AssetSelector()
        asset = _make_asset_record()

        style_anchor = np.random.randn(149).astype(np.float32)
        style_anchor = style_anchor / np.linalg.norm(style_anchor)

        keyframes = [_make_keyframe(asset.id, i) for i in range(3)]
        keyframes[1] = KeyframeRecord(
            id=None, asset_id=asset.id, frame_index=1,
            timestamp_sec=0.5,
            content_embedding=keyframes[1].content_embedding,
            style_embedding=style_anchor.copy(),
        )

        query_vec = np.random.randn(1152).astype(np.float32)
        query_vec = query_vec / np.linalg.norm(query_vec)

        score, _ = selector._score_candidate(
            asset=asset, query_embeddings=[query_vec],
            style_anchor=style_anchor, style_consistency=0.5,
            segment_target_duration=5.0, selected_asset_ids=set(),
            keyframes=keyframes,
        )
        assert score > 0.3

    def test_fallback_when_no_keyframes(self):
        """Without keyframes, scoring falls back to aggregate embedding."""
        selector = AssetSelector()
        asset = _make_asset_record()
        query_vec = np.random.randn(1152).astype(np.float32)
        query_vec = query_vec / np.linalg.norm(query_vec)

        score_none, _ = selector._score_candidate(
            asset=asset, query_embeddings=[query_vec],
            style_anchor=None, style_consistency=0.0,
            segment_target_duration=5.0, selected_asset_ids=set(),
            keyframes=None,
        )
        score_empty, _ = selector._score_candidate(
            asset=asset, query_embeddings=[query_vec],
            style_anchor=None, style_consistency=0.0,
            segment_target_duration=5.0, selected_asset_ids=set(),
            keyframes=[],
        )
        assert abs(score_none - score_empty) < 1e-6


class TestAlternatives:
    def test_fill_duration_captures_alternatives(self):
        """_fill_duration returns alternatives for each picked asset."""
        selector = AssetSelector()

        segment = _make_segment(target_duration=5.0)

        assets = []
        for i in range(6):
            a = _make_asset_record(
                file_path=f"/clips/alt_{i}.mp4",
                filename=f"alt_{i}.mp4",
                duration_seconds=3.0,
            )
            assets.append(a)

        query_emb = [np.random.randn(1152).astype(np.float32)]
        query_emb[0] = query_emb[0] / np.linalg.norm(query_emb[0])
        scored = [((10.0 - i, None), a) for i, a in enumerate(assets)]

        sa = selector._fill_duration(segment, scored, query_emb, None)

        assert len(sa.assets) == 2
        assert sa.assets[0].filename == "alt_0.mp4"
        assert sa.assets[1].filename == "alt_1.mp4"

        assert len(sa.alternatives) == 2
        assert len(sa.alternatives[0]) <= 5
        assert len(sa.alternatives[1]) <= 5
        picked_ids = {a.id for a in sa.assets}
        for alt_list in sa.alternatives:
            for alt in alt_list:
                assert alt.id not in picked_ids


class TestScoreCandidateReturnsAnchor:
    def test_score_candidate_returns_tuple_with_anchor_ts(self):
        """_score_candidate returns (score, anchor_keyframe_ts)."""
        from src.assets.database import KeyframeRecord

        selector = AssetSelector()
        aid = uuid.uuid4()
        query = np.array([1.0, 0.0] + [0.0] * 1150, dtype=np.float32)
        query = query / np.linalg.norm(query)
        kf_vec = query.copy()
        kf = KeyframeRecord(
            asset_id=aid,
            frame_index=0,
            timestamp_sec=1.25,
            content_embedding=kf_vec,
            style_embedding=np.zeros(149, dtype=np.float32),
        )
        asset = _make_asset_record(id=aid, duration_seconds=3.0)
        result = selector._score_candidate(
            asset=asset,
            query_embeddings=[query],
            style_anchor=None,
            style_consistency=0.0,
            segment_target_duration=3.0,
            selected_asset_ids=set(),
            keyframes=[kf],
        )
        assert isinstance(result, tuple)
        assert len(result) == 2
        score, anchor_ts = result
        assert anchor_ts == 1.25
        assert score > 0.0

    def test_score_candidate_returns_none_anchor_without_keyframes(self):
        selector = AssetSelector()
        query = np.array([1.0, 0.0] + [0.0] * 1150, dtype=np.float32)
        query = query / np.linalg.norm(query)
        asset = _make_asset_record(duration_seconds=3.0)
        score, anchor_ts = selector._score_candidate(
            asset=asset,
            query_embeddings=[query],
            style_anchor=None,
            style_consistency=0.0,
            segment_target_duration=3.0,
            selected_asset_ids=set(),
            keyframes=None,
        )
        assert anchor_ts is None
        assert isinstance(score, float)

    def test_score_candidate_returns_zero_tuple_for_missing_embedding(self):
        selector = AssetSelector()
        asset = _make_asset_record(content_embedding=None)
        score, anchor_ts = selector._score_candidate(
            asset=asset,
            query_embeddings=[],
            style_anchor=None,
            style_consistency=0.0,
            segment_target_duration=3.0,
            selected_asset_ids=set(),
        )
        assert score == 0.0
        assert anchor_ts is None


class TestFillByCutCount:
    def _setup_selector_and_segment(self, cut_dur=1.0, target_dur=6.0):
        segment = _make_segment(target_duration=target_dur)
        selector = AssetSelector(target_cut_duration=cut_dur)
        return selector, segment

    def _make_scored(self, assets_with_anchors):
        """Build the 'scored' list format the fill methods expect.

        assets_with_anchors: list of (asset, score, anchor_ts) tuples
        Returns list[tuple[tuple[float, float|None], AssetRecord]] sorted by score desc.
        """
        scored = [((score, anchor_ts), asset) for asset, score, anchor_ts in assets_with_anchors]
        scored.sort(key=lambda x: x[0][0], reverse=True)
        return scored

    def test_fill_by_cut_count_basic(self):
        """6s segment with cut_rhythm=1.0 -> 6 clips picked, each TrimSpec dur 1.0."""
        selector, segment = self._setup_selector_and_segment(cut_dur=1.0, target_dur=6.0)
        assets = [_make_asset_record(duration_seconds=3.0) for _ in range(10)]
        scored = self._make_scored([(a, 0.9 - i * 0.01, 1.5) for i, a in enumerate(assets)])
        sa = selector._fill_by_cut_count(segment, scored, [], None, keyframes_map={})
        assert len(sa.assets) == 6
        assert len(sa.clip_trim_specs) == 6
        for spec in sa.clip_trim_specs:
            assert spec.duration_sec == pytest.approx(1.0)

    def test_fill_by_cut_count_exact_total_duration(self):
        """sum(spec.duration_sec) must equal segment.target_duration exactly."""
        selector, segment = self._setup_selector_and_segment(cut_dur=1.0, target_dur=7.0)
        assets = [_make_asset_record(duration_seconds=3.0) for _ in range(10)]
        scored = self._make_scored([(a, 0.9, 1.5) for a in assets])
        sa = selector._fill_by_cut_count(segment, scored, [], None, keyframes_map={})
        total = sum(spec.duration_sec for spec in sa.clip_trim_specs)
        assert total == pytest.approx(segment.target_duration, abs=1e-6)

    def test_trim_spec_anchored_on_matched_keyframe(self):
        """Trim window is centered on the anchor_ts (clamped to clip bounds)."""
        selector, segment = self._setup_selector_and_segment(cut_dur=1.0, target_dur=1.0)
        a = _make_asset_record(duration_seconds=3.0)
        scored = self._make_scored([(a, 0.9, 2.0)])  # anchor at 2.0 -> start ~1.5
        sa = selector._fill_by_cut_count(segment, scored, [], None, keyframes_map={})
        assert sa.clip_trim_specs[0].start_sec == pytest.approx(1.5, abs=1e-6)
        assert sa.clip_trim_specs[0].anchor_keyframe_ts == 2.0

    def test_trim_spec_clamped_at_clip_start(self):
        """When anchor is near t=0, start_sec clamps to 0."""
        selector, segment = self._setup_selector_and_segment(cut_dur=1.0, target_dur=1.0)
        a = _make_asset_record(duration_seconds=3.0)
        scored = self._make_scored([(a, 0.9, 0.2)])
        sa = selector._fill_by_cut_count(segment, scored, [], None, keyframes_map={})
        assert sa.clip_trim_specs[0].start_sec == 0.0

    def test_trim_spec_clamped_at_clip_end(self):
        """When anchor is near clip end, start_sec clamps so start+dur <= clip_dur."""
        selector, segment = self._setup_selector_and_segment(cut_dur=1.0, target_dur=1.0)
        a = _make_asset_record(duration_seconds=3.0)
        scored = self._make_scored([(a, 0.9, 2.9)])
        sa = selector._fill_by_cut_count(segment, scored, [], None, keyframes_map={})
        spec = sa.clip_trim_specs[0]
        assert spec.start_sec + spec.duration_sec <= 3.0 + 1e-6

    def test_fill_by_cut_count_skips_short_clips(self):
        """Clips shorter than cut_dur are skipped (not crashed on)."""
        selector, segment = self._setup_selector_and_segment(cut_dur=1.0, target_dur=3.0)
        short = _make_asset_record(duration_seconds=0.5, filename="short.mp4")
        long1 = _make_asset_record(duration_seconds=2.0, filename="long1.mp4")
        long2 = _make_asset_record(duration_seconds=2.0, filename="long2.mp4")
        long3 = _make_asset_record(duration_seconds=2.0, filename="long3.mp4")
        scored = self._make_scored([
            (short, 0.99, 0.25),
            (long1, 0.9, 1.0),
            (long2, 0.85, 1.0),
            (long3, 0.8, 1.0),
        ])
        sa = selector._fill_by_cut_count(segment, scored, [], None, keyframes_map={})
        assert len(sa.assets) == 3
        assert all(a.filename != "short.mp4" for a in sa.assets)

    def test_fill_by_cut_count_fallback_when_no_valid_candidates(self):
        """All clips too short -> falls back to _fill_by_duration."""
        selector, segment = self._setup_selector_and_segment(cut_dur=2.0, target_dur=4.0)
        a1 = _make_asset_record(duration_seconds=1.0, filename="a.mp4")
        a2 = _make_asset_record(duration_seconds=1.0, filename="b.mp4")
        scored = self._make_scored([(a1, 0.9, 0.5), (a2, 0.85, 0.5)])
        sa = selector._fill_by_cut_count(segment, scored, [], None, keyframes_map={})
        assert len(sa.assets) >= 1
        assert sa.clip_trim_specs == []

    def test_fill_by_cut_count_uses_clip_midpoint_when_no_anchor(self):
        """When anchor_ts is None, trim centers on clip midpoint."""
        selector, segment = self._setup_selector_and_segment(cut_dur=1.0, target_dur=1.0)
        a = _make_asset_record(duration_seconds=3.0)
        scored = self._make_scored([(a, 0.9, None)])
        sa = selector._fill_by_cut_count(segment, scored, [], None, keyframes_map={})
        assert sa.clip_trim_specs[0].start_sec == pytest.approx(1.0, abs=1e-6)


class TestFetchCandidatesOversample:
    def test_oversample_scales_with_cuts_needed(self):
        """When target_cut_duration is set, limit passed to DB is at least
        cuts_needed * candidates_per_query."""
        selector = AssetSelector(candidates_per_query=10, target_cut_duration=1.0)
        mock_db = MagicMock()
        mock_db.search_by_content.return_value = []
        query = np.random.randn(1152).astype(np.float32)
        query = query / np.linalg.norm(query)

        selector._fetch_candidates(
            query_embeddings=[query],
            database=mock_db,
            limit=30,
            tags=None,
            segment_target_duration=6.0,
        )
        call_kwargs = mock_db.search_by_content.call_args
        assert call_kwargs.kwargs["limit"] >= 60

    def test_no_oversample_when_cut_rhythm_off(self):
        """Without target_cut_duration, limit is unchanged."""
        selector = AssetSelector(candidates_per_query=10, target_cut_duration=None)
        mock_db = MagicMock()
        mock_db.search_by_content.return_value = []
        query = np.random.randn(1152).astype(np.float32)
        query = query / np.linalg.norm(query)

        selector._fetch_candidates(
            query_embeddings=[query],
            database=mock_db,
            limit=30,
            tags=None,
            segment_target_duration=6.0,
        )
        call_kwargs = mock_db.search_by_content.call_args
        assert call_kwargs.kwargs["limit"] == 30


class TestSelectCutDurationOverride:
    def test_select_accepts_target_cut_duration_override(self):
        """select(target_cut_duration=X) overrides the instance default for one call."""
        selector = AssetSelector(target_cut_duration=None)
        segments = [_make_segment(segment_type="hook", target_duration=3.0)]
        style_config = StyleConfig(consistency=0.0, anchor_mode="first_clip", reference_path=None)

        asset = _make_asset_record(duration_seconds=3.0)
        db = _mock_db_returning([asset])
        svc = _mock_embedding_service()

        called_with_target = {}
        original = selector._fill_by_cut_count
        def patched(*args, **kwargs):
            called_with_target["called"] = True
            called_with_target["target"] = selector.target_cut_duration
            return original(*args, **kwargs)
        selector._fill_by_cut_count = patched

        # Without override: should NOT call _fill_by_cut_count
        selector.select(segments, style_config, db, svc)
        assert "called" not in called_with_target

        # With override: _fill_by_cut_count should fire
        selector.select(segments, style_config, db, svc, target_cut_duration=1.0)
        assert called_with_target.get("called") is True
        # After the call, instance default restored
        assert selector.target_cut_duration is None

    def test_select_rejects_invalid_override(self):
        """Out-of-range override raises ValueError."""
        selector = AssetSelector()
        segments = [_make_segment(target_duration=3.0)]
        style_config = StyleConfig(consistency=0.0, anchor_mode="first_clip", reference_path=None)
        db = _mock_db_returning([_make_asset_record()])
        svc = _mock_embedding_service()

        with pytest.raises(ValueError, match="target_cut_duration"):
            selector.select(segments, style_config, db, svc, target_cut_duration=0.1)


class TestCutDurationInvariants:
    """Regression guards for the cut-rhythm feature's core invariants."""

    def _make_scored(self, assets_with_anchors):
        scored = [((score, anchor_ts), asset) for asset, score, anchor_ts in assets_with_anchors]
        scored.sort(key=lambda x: x[0][0], reverse=True)
        return scored

    def test_none_cut_duration_preserves_legacy_output(self):
        """I2: target_cut_duration=None produces the same picks and no trim specs.

        Guards against accidental changes to the _fill_duration dispatch or the
        _fill_by_duration body shifting behavior on the default path.
        """
        # Fixed scored list with deterministic ordering
        assets = [
            _make_asset_record(filename=f"a{i}.mp4", duration_seconds=2.5)
            for i in range(5)
        ]
        scored = self._make_scored([
            (assets[0], 0.95, 1.0),
            (assets[1], 0.80, 1.0),
            (assets[2], 0.70, 1.0),
            (assets[3], 0.60, 1.0),
            (assets[4], 0.50, 1.0),
        ])
        segment = _make_segment(target_duration=5.0)

        # Legacy path
        legacy = AssetSelector(target_cut_duration=None)
        sa_legacy = legacy._fill_duration(segment, scored, [], None, keyframes_map={})

        # Same selector, confirmed to go through _fill_by_duration
        assert sa_legacy.clip_trim_specs == []  # legacy never emits trim specs
        assert len(sa_legacy.assets) == 2  # 2 × 2.5s == 5.0s target
        assert sa_legacy.assets[0].filename == "a0.mp4"  # highest score
        assert sa_legacy.assets[1].filename == "a1.mp4"
        # Legacy flag — fills via duration summation, no trim anchoring
        assert sa_legacy.total_duration == 5.0

    def test_cut_duration_none_dispatches_to_legacy_body(self):
        """I2: Explicit guard that _fill_duration(...) with None uses _fill_by_duration."""
        selector = AssetSelector(target_cut_duration=None)
        called = {}
        original_legacy = selector._fill_by_duration
        original_cut = selector._fill_by_cut_count

        def patched_legacy(*args, **kwargs):
            called["legacy"] = True
            return original_legacy(*args, **kwargs)
        def patched_cut(*args, **kwargs):
            called["cut"] = True
            return original_cut(*args, **kwargs)

        selector._fill_by_duration = patched_legacy
        selector._fill_by_cut_count = patched_cut

        assets = [_make_asset_record(duration_seconds=2.0)]
        scored = self._make_scored([(assets[0], 0.9, 1.0)])
        segment = _make_segment(target_duration=2.0)
        selector._fill_duration(segment, scored, [], None, keyframes_map={})

        assert called.get("legacy") is True
        assert "cut" not in called

    @pytest.mark.parametrize("target_dur,cut_dur", [
        (7.3, 1.0),    # non-divisible, small drift
        (5.5, 1.2),    # non-divisible, different ratio
        (3.333, 0.7),  # repeating decimal
        (10.0, 1.0),   # exact — baseline
        (2.9, 1.0),    # cuts_needed rounds to 3, actual 0.9667
    ])
    def test_sum_of_trim_durations_equals_target(self, target_dur, cut_dur):
        """I3: sum(spec.duration_sec) == segment.target_duration exactly.

        Covers non-integer-divisible cases the original test missed, exercising
        the FP-drift property the spec claims.
        """
        selector = AssetSelector(target_cut_duration=cut_dur)
        segment = _make_segment(target_duration=target_dur)
        # Enough long clips so the pool never runs out
        assets = [_make_asset_record(duration_seconds=5.0) for _ in range(20)]
        scored = self._make_scored([(a, 0.9 - i * 0.01, 2.0) for i, a in enumerate(assets)])
        sa = selector._fill_by_cut_count(segment, scored, [], None, keyframes_map={})
        total = sum(spec.duration_sec for spec in sa.clip_trim_specs)
        assert total == pytest.approx(target_dur, abs=1e-9), (
            f"FP drift: sum={total!r}, target={target_dur!r}, "
            f"cuts={len(sa.clip_trim_specs)}, actual_cut={sa.clip_trim_specs[0].duration_sec!r}"
        )


def test_top_k_per_query_widens_candidate_pool():
    selector = AssetSelector(top_k_per_query=24)
    assert selector.top_k_per_query == 24


# ---- Stub DBs for RRF integration tests ----
import pytest


@pytest.fixture
def stub_db_with_visual_only():
    """DB where all assets have caption_embedding=None → caption search returns []."""
    from src.assets.database import AssetRecord
    import numpy as np, uuid

    class _Stub:
        def __init__(self):
            self._assets = [
                AssetRecord(
                    file_path=f"/p{i}", filename=f"f{i}", id=uuid.uuid4(),
                    duration_seconds=2.0,
                    content_embedding=np.ones(1152, dtype=np.float32) * (1.0 - i * 0.1),
                    style_embedding=np.zeros(149, dtype=np.float32),
                )
                for i in range(5)
            ]
        def search_by_content(self, embedding, limit, filters=None, character_id=None,
                              min_character_confidence=0.4):
            return self._assets[:limit]
        def search_by_caption_text(self, embedding, limit, filters=None):
            return []
        def get_keyframes_for_assets(self, asset_ids):
            return {}

    return _Stub()


@pytest.fixture
def stub_db_hybrid():
    """DB where caption search promotes a specific asset."""
    from src.assets.database import AssetRecord
    import numpy as np, uuid

    class _Stub:
        def __init__(self):
            self._visual = [
                AssetRecord(file_path=f"/v{i}", filename=f"v{i}", id=uuid.uuid4(),
                            duration_seconds=2.0,
                            content_embedding=np.ones(1152, dtype=np.float32),
                            style_embedding=np.zeros(149, dtype=np.float32))
                for i in range(3)
            ]
            self.boosted_id = self._visual[1].id
            # v1 at rank-1 in caption, v0 demoted to rank-3 → v1 wins RRF tiebreak
            self._caption = [self._visual[1], self._visual[2], self._visual[0]]
        def search_by_content(self, embedding, limit, filters=None, character_id=None,
                              min_character_confidence=0.4):
            return self._visual[:limit]
        def search_by_caption_text(self, embedding, limit, filters=None):
            return self._caption[:limit]
        def get_keyframes_for_assets(self, asset_ids):
            return {}

    return _Stub()


@pytest.fixture
def stub_db_caption_raises():
    """DB whose caption search raises — visual-only fallback must engage."""
    from src.assets.database import AssetRecord
    import numpy as np, uuid

    class _Stub:
        def __init__(self):
            self._visual = [
                AssetRecord(file_path=f"/v{i}", filename=f"v{i}", id=uuid.uuid4(),
                            duration_seconds=2.0,
                            content_embedding=np.ones(1152, dtype=np.float32),
                            style_embedding=np.zeros(149, dtype=np.float32))
                for i in range(3)
            ]
        def search_by_content(self, embedding, limit, filters=None, character_id=None,
                              min_character_confidence=0.4):
            return self._visual[:limit]
        def search_by_caption_text(self, embedding, limit, filters=None):
            raise RuntimeError("caption search broken")
        def get_keyframes_for_assets(self, asset_ids):
            return {}

    return _Stub()


def test_fetch_candidates_unchanged_when_all_captions_null(stub_db_with_visual_only):
    import numpy as np
    from src.pipeline.asset_selector import AssetSelector

    selector = AssetSelector()
    q = np.ones(1152, dtype=np.float32)
    candidates_hybrid, _ = selector._fetch_candidates(
        query_embeddings=[q], database=stub_db_with_visual_only, limit=5,
    )

    visual_only_results = stub_db_with_visual_only.search_by_content(q, limit=5)
    assert list(candidates_hybrid.keys()) == [a.id for a in visual_only_results]


def test_fetch_candidates_uses_rrf_when_captions_present(stub_db_hybrid):
    import numpy as np
    from src.pipeline.asset_selector import AssetSelector

    selector = AssetSelector()
    q = np.ones(1152, dtype=np.float32)
    candidates, _ = selector._fetch_candidates(
        query_embeddings=[q], database=stub_db_hybrid, limit=5,
    )

    first_id = next(iter(candidates))
    assert first_id == stub_db_hybrid.boosted_id


def test_fetch_candidates_falls_back_to_visual_when_caption_search_raises(
    stub_db_caption_raises, caplog,
):
    import numpy as np
    from src.pipeline.asset_selector import AssetSelector

    selector = AssetSelector()
    q = np.ones(1152, dtype=np.float32)
    candidates, _ = selector._fetch_candidates(
        query_embeddings=[q], database=stub_db_caption_raises, limit=5,
    )
    assert len(candidates) > 0
    assert any("caption retrieval failed" in rec.message.lower() for rec in caplog.records)


def test_fetch_candidates_respects_kill_switch(stub_db_hybrid, monkeypatch):
    import numpy as np
    from src.config import settings
    from src.pipeline.asset_selector import AssetSelector

    monkeypatch.setattr(settings, "enable_caption_retrieval", False)

    selector = AssetSelector()
    q = np.ones(1152, dtype=np.float32)
    candidates, _ = selector._fetch_candidates(
        query_embeddings=[q], database=stub_db_hybrid, limit=5,
    )
    visual_only = stub_db_hybrid.search_by_content(q, limit=5)
    assert next(iter(candidates)) == visual_only[0].id


def test_fetch_candidates_tag_fallback_still_uses_caption_search():
    """Regression pin: the tag-fallback path must honor hybrid retrieval.

    When tags return < MIN_TAG_CANDIDATES visual hits, the fallback re-queries
    without tags. That fallback must also consult caption search — otherwise
    sparse-tag briefs silently revert to visual-only even with the feature on.
    """
    from unittest.mock import MagicMock
    import numpy as np
    import uuid
    from src.assets.database import AssetRecord
    from src.pipeline.asset_selector import AssetSelector

    # Mock DB that returns only 3 visual assets (< MIN_TAG_CANDIDATES=10)
    # regardless of filter, so the tag-fallback branch fires.
    visual_assets = [
        AssetRecord(
            file_path=f"/v{i}", filename=f"v{i}", id=uuid.uuid4(),
            duration_seconds=2.0,
            content_embedding=np.ones(1152, dtype=np.float32),
            style_embedding=np.zeros(149, dtype=np.float32),
        )
        for i in range(3)
    ]
    db = MagicMock()
    db.search_by_content.return_value = visual_assets
    db.search_by_caption_text.return_value = []  # empty is fine; we only care it's called

    selector = AssetSelector()
    q = np.ones(1152, dtype=np.float32)
    selector._fetch_candidates(
        query_embeddings=[q], database=db, limit=5, tags=["fashion"],
    )

    # Two call phases: (1) initial tag-filtered search; (2) tag-fallback re-query.
    # Both phases must consult caption search when the feature is enabled.
    # Minimum 2 total calls (one for each phase with a single q_emb).
    assert db.search_by_caption_text.call_count >= 2, (
        f"Tag fallback did not call search_by_caption_text "
        f"(only {db.search_by_caption_text.call_count} call(s))"
    )
