"""Integration tests for Phase 2c clip card rendering.

All Streamlit calls are mocked — tests run without a running Streamlit server.
"""
from __future__ import annotations

from unittest.mock import MagicMock, patch
from uuid import uuid4

import numpy as np
import pytest

from src.assets.database import AssetRecord
from src.pipeline.shot_planner import Shot


def _mk_asset(duration: float = 3.0) -> AssetRecord:
    return AssetRecord(
        id=uuid4(),
        file_path="clip.mp4",
        filename="clip.mp4",
        duration_seconds=duration,
        content_embedding=np.ones(1152, dtype=np.float32),
        style_embedding=np.ones(1152, dtype=np.float32),
    )


def _mk_shot(narration: str = "Test narration excerpt") -> Shot:
    return Shot(
        index=0,
        start_sec=0.0,
        end_sec=1.5,
        narration_excerpt=narration,
        visual_queries=["bright outdoor scene"],
    )


def _mk_mock_st():
    mock_st = MagicMock()
    col_video, col_info = MagicMock(), MagicMock()
    col_video.__enter__ = lambda s: s
    col_video.__exit__ = MagicMock(return_value=False)
    col_info.__enter__ = lambda s: s
    col_info.__exit__ = MagicMock(return_value=False)
    mock_st.columns.return_value = [col_video, col_info]
    return mock_st


class TestShotExcerptCaption:
    def _call_render(self, shot, mock_st):
        from src.ui.views.step3_helpers import render_clip_card
        with patch("src.ui.views.step3_helpers.st", mock_st):
            render_clip_card(
                asset=_mk_asset(),
                content_score=0.8,
                style_score=0.7,
                clip_key="s0_c0",
                shot=shot,
            )

    def test_shot_excerpt_rendered_when_shot_set(self):
        mock_st = _mk_mock_st()
        self._call_render(shot=_mk_shot("Test narration excerpt"), mock_st=mock_st)
        caption_calls = [str(c) for c in mock_st.caption.call_args_list]
        assert any("🎬 Shot:" in c for c in caption_calls), (
            f"Expected '🎬 Shot:' in one of: {caption_calls}"
        )

    def test_shot_excerpt_not_rendered_when_shot_is_none(self):
        mock_st = _mk_mock_st()
        self._call_render(shot=None, mock_st=mock_st)
        caption_calls = [str(c) for c in mock_st.caption.call_args_list]
        assert not any("🎬 Shot:" in c for c in caption_calls)

    def test_shot_excerpt_truncated_at_60_chars(self):
        long_narration = "A" * 80
        mock_st = _mk_mock_st()
        self._call_render(shot=_mk_shot(long_narration), mock_st=mock_st)
        caption_calls = [str(c) for c in mock_st.caption.call_args_list]
        shot_captions = [c for c in caption_calls if "🎬 Shot:" in c]
        assert shot_captions
        assert "A" * 80 not in shot_captions[0]
        assert "…" in shot_captions[0] or "..." in shot_captions[0]


class TestJudgeBadgeRendering:
    def _caption_calls(self, judge_score, threshold=0.65):
        from src.ui.views.step3_helpers import render_clip_card
        mock_st = _mk_mock_st()
        with patch("src.ui.views.step3_helpers.st", mock_st):
            render_clip_card(
                asset=_mk_asset(),
                content_score=0.8,
                style_score=0.7,
                clip_key="s0_c0",
                judge_score=judge_score,
                judge_review_threshold=threshold,
            )
        return [str(c) for c in mock_st.caption.call_args_list]

    def test_green_badge_at_high_score(self):
        calls = self._caption_calls(0.90)
        assert any(":green[0.90]" in c for c in calls), calls

    def test_orange_badge_at_moderate_score(self):
        calls = self._caption_calls(0.72)
        assert any(":orange[0.72]" in c for c in calls), calls

    def test_red_badge_at_low_score(self):
        calls = self._caption_calls(0.55)
        assert any(":red[0.55]" in c for c in calls), calls

    def test_gray_badge_when_no_judge_score(self):
        calls = self._caption_calls(None)
        assert any(":gray[no judge]" in c for c in calls), calls


class TestNeedsReviewWarning:
    def _caption_texts(self, judge_score, threshold=0.65):
        from src.ui.views.step3_helpers import render_clip_card
        mock_st = _mk_mock_st()
        with patch("src.ui.views.step3_helpers.st", mock_st):
            render_clip_card(
                asset=_mk_asset(),
                content_score=0.8,
                style_score=0.7,
                clip_key="s0_c0",
                judge_score=judge_score,
                judge_review_threshold=threshold,
            )
        return [str(c) for c in mock_st.caption.call_args_list]

    def test_warning_shown_when_score_below_threshold(self):
        calls = self._caption_texts(0.52)
        assert any("⚠️" in c for c in calls), f"Expected ⚠️: {calls}"

    def test_warning_not_shown_when_score_above_threshold(self):
        calls = self._caption_texts(0.71)
        assert not any("⚠️" in c for c in calls)

    def test_warning_not_shown_when_no_judge_score(self):
        calls = self._caption_texts(None)
        assert not any("⚠️" in c for c in calls)


# ---------------------------------------------------------------------------
# Task 6: rewritten segment badge
# ---------------------------------------------------------------------------

class TestRewrittenBadge:
    """🔄 Rewritten badge renders when segment_index is in sa.rewritten_segments."""

    def _mk_sa(self, rewritten_segments):
        from src.pipeline.asset_selector import SegmentAssets
        from src.pipeline.brief_processor import ScriptSegment
        seg = ScriptSegment(
            segment_text="Buy now and save big.",
            segment_type="cta",
            target_duration=3.0,
            visual_search_queries=["product close-up"],
            visual_style_hint="",
        )
        return SegmentAssets(
            segment=seg,
            assets=[_mk_asset()],
            total_duration=3.0,
            needs_trimming=False,
            avg_content_score=0.7,
            avg_style_score=0.7,
            per_asset_content_scores=[0.7],
            per_asset_style_scores=[0.7],
            rewritten_segments=rewritten_segments,
        )

    def _mk_mock_st_for_segment(self):
        mock_st = MagicMock()
        mock_st.columns.return_value = [
            MagicMock(__enter__=lambda s: s, __exit__=MagicMock(return_value=False)),
            MagicMock(__enter__=lambda s: s, __exit__=MagicMock(return_value=False)),
        ]
        mock_st.checkbox.return_value = False
        mock_st.session_state = MagicMock()
        mock_st.session_state.get.return_value = None
        return mock_st

    def test_badge_shown_when_segment_in_set(self):
        from src.ui.views.step3_helpers import render_segment_clips
        mock_st = self._mk_mock_st_for_segment()
        sa = self._mk_sa(rewritten_segments={0})
        selection = MagicMock()
        with patch("src.ui.views.step3_helpers.st", mock_st):
            render_segment_clips(
                segment_index=0,
                sa=sa,
                selection=selection,
                default_transition=None,
                global_clip_offset=0,
            )
        markdown_calls = [str(c) for c in mock_st.markdown.call_args_list]
        assert any("🔄" in c and "Rewritten" in c for c in markdown_calls), (
            f"Expected '🔄 Rewritten' in: {markdown_calls}"
        )

    def test_badge_hidden_when_rewritten_segments_is_none(self):
        from src.ui.views.step3_helpers import render_segment_clips
        mock_st = self._mk_mock_st_for_segment()
        sa = self._mk_sa(rewritten_segments=None)
        selection = MagicMock()
        with patch("src.ui.views.step3_helpers.st", mock_st):
            render_segment_clips(
                segment_index=0,
                sa=sa,
                selection=selection,
                default_transition=None,
                global_clip_offset=0,
            )
        markdown_calls = [str(c) for c in mock_st.markdown.call_args_list]
        assert not any("🔄" in c for c in markdown_calls), (
            f"Unexpected '🔄' in: {markdown_calls}"
        )
