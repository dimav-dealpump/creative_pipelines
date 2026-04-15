"""Phase 2d fields on SegmentAssets default correctly."""
from __future__ import annotations
from src.pipeline.asset_selector import SegmentAssets
from src.pipeline.brief_processor import ScriptSegment


def _make_segment() -> ScriptSegment:
    return ScriptSegment(
        segment_text="Test narration",
        segment_type="body",
        target_duration=5.0,
        visual_search_queries=["test"],
        visual_style_hint="cinematic",
    )


class TestSegmentAssetsPhase2dFields:
    def _minimal(self, **kwargs) -> SegmentAssets:
        defaults = dict(
            segment=_make_segment(),
            assets=[],
            total_duration=0.0,
            needs_trimming=False,
            avg_content_score=0.0,
            avg_style_score=0.0,
            per_asset_content_scores=[],
            per_asset_style_scores=[],
        )
        defaults.update(kwargs)
        return SegmentAssets(**defaults)

    def test_original_narration_defaults_none(self):
        sa = self._minimal()
        assert sa.original_narration is None

    def test_needs_review_defaults_false(self):
        sa = self._minimal()
        assert sa.needs_review is False

    def test_original_narration_accepts_string(self):
        sa = self._minimal(original_narration="Old text")
        assert sa.original_narration == "Old text"

    def test_needs_review_can_be_set_true(self):
        sa = self._minimal(needs_review=True)
        assert sa.needs_review is True
