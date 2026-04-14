"""Tests for VisionJudge.score_single (Phase 2c)."""
from __future__ import annotations

from unittest.mock import MagicMock, patch
from uuid import uuid4

import numpy as np
import pytest

from src.pipeline.vision_judge import JudgeVerdict, VisionJudge


def _mk_judge() -> VisionJudge:
    """VisionJudge with a mock genai client."""
    mock_client = MagicMock()
    return VisionJudge(genai_client=mock_client)


def _mk_asset(asset_id=None):
    from src.assets.database import AssetRecord
    return AssetRecord(
        id=asset_id or uuid4(),
        file_path="clip.mp4",
        filename="clip.mp4",
        duration_seconds=3.0,
        content_embedding=np.ones(1152, dtype=np.float32),
        style_embedding=np.ones(1152, dtype=np.float32),
    )


class TestScoreSingle:
    def test_returns_normalized_float(self):
        """score_single returns rank's integer score divided by 100."""
        judge = _mk_judge()
        asset = _mk_asset()

        fake_verdict = JudgeVerdict(asset_id=str(asset.id), score=78, reason="good")
        mock_db = MagicMock()
        mock_db.get_keyframes_for_assets.return_value = {asset.id: []}

        with patch.object(judge, "rank", return_value=[fake_verdict]) as mock_rank:
            result = judge.score_single(
                asset=asset,
                visual_queries=["bright scene"],
                narration_excerpt="Buy now.",
                database=mock_db,
            )

        assert abs(result - 0.78) < 1e-6
        mock_rank.assert_called_once()

    def test_returns_0_when_rank_empty(self):
        """Empty rank result (no candidates matched) returns 0.0."""
        judge = _mk_judge()
        asset = _mk_asset()
        mock_db = MagicMock()
        mock_db.get_keyframes_for_assets.return_value = {asset.id: []}

        with patch.object(judge, "rank", return_value=[]):
            result = judge.score_single(
                asset=asset,
                visual_queries=["scene"],
                narration_excerpt="x",
                database=mock_db,
            )

        assert result == 0.0

    def test_passes_narration_and_queries_to_rank(self):
        """rank() receives the narration_excerpt and visual_queries verbatim."""
        judge = _mk_judge()
        asset = _mk_asset()
        mock_db = MagicMock()
        mock_db.get_keyframes_for_assets.return_value = {asset.id: []}

        with patch.object(judge, "rank", return_value=[]) as mock_rank:
            judge.score_single(
                asset=asset,
                visual_queries=["outdoor scene", "sunshine"],
                narration_excerpt="Feel the warmth.",
                database=mock_db,
            )

        call_kwargs = mock_rank.call_args
        assert call_kwargs[1].get("narration_excerpt") == "Feel the warmth." or \
               (call_kwargs[0] and call_kwargs[0][0] == "Feel the warmth.")
        # visual_queries must be passed through
        all_args = str(call_kwargs)
        assert "outdoor scene" in all_args

    def test_propagates_rank_exception(self):
        """If rank() raises, score_single lets it propagate (caller handles it)."""
        judge = _mk_judge()
        asset = _mk_asset()
        mock_db = MagicMock()
        mock_db.get_keyframes_for_assets.return_value = {asset.id: []}

        with patch.object(judge, "rank", side_effect=RuntimeError("Gemini error")):
            with pytest.raises(RuntimeError, match="Gemini error"):
                judge.score_single(
                    asset=asset,
                    visual_queries=["q"],
                    narration_excerpt="x",
                    database=mock_db,
                )
