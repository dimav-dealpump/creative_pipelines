"""Tests for aligned-mode progress callback."""
from __future__ import annotations

from unittest.mock import MagicMock, patch

import pytest


class TestAlignedProgressCallback:
    def test_callback_receives_stage_events(self):
        """Progress callback fires for each aligned-selection stage."""
        from src.ui.pipeline_runner import PipelineRunner

        runner = PipelineRunner.__new__(PipelineRunner)
        runner.tier = "aligned"
        runner.total_shot_planner_cost_usd = 0.0
        runner.total_rewrite_cost_usd = 0.0

        callback = MagicMock()

        mock_shot_plan = MagicMock()
        mock_selection = MagicMock()
        mock_selection.segment_assets = []

        with patch.object(runner, "plan_shots", return_value=mock_shot_plan), \
             patch.object(runner, "select_assets", return_value=mock_selection):

            runner._attempt_aligned_selection(
                processed=MagicMock(segments=[]),
                voiceover_result=MagicMock(),
                brief=MagicMock(),
                progress_callback=callback,
            )

        callback.assert_any_call("Planning shots", None)
        callback.assert_any_call("Selecting assets", None)
        callback.assert_any_call("Complete", None)
        assert callback.call_count >= 3
