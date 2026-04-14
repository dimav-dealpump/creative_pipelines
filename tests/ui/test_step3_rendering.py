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
