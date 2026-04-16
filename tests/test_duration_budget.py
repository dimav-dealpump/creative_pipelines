"""Tests for VO-driven per-segment budget reallocation."""
from __future__ import annotations

import pytest
from unittest.mock import MagicMock

from src.ui.pipeline_runner import recompute_segment_budgets


class TestRecomputeSegmentBudgets:
    def _make_segment(self, target_duration: float) -> MagicMock:
        seg = MagicMock()
        seg.target_duration = target_duration
        return seg

    def test_vo_exceeds_target_updates_budgets(self):
        """When VO is longer than target, segment budgets become VO durations."""
        segments = [self._make_segment(10.0), self._make_segment(10.0), self._make_segment(10.0)]
        vo_durations = [14.0, 15.0, 13.0]  # total 42s vs 30s target

        warnings = recompute_segment_budgets(segments, vo_durations)

        assert segments[0].target_duration == 14.0
        assert segments[1].target_duration == 15.0
        assert segments[2].target_duration == 13.0
        assert len(warnings) == 3
        assert warnings[0]["segment_type"] == segments[0].segment_type
        assert warnings[0]["overshoot"] == pytest.approx(4.0)

    def test_no_warning_when_within_threshold(self):
        """No warning when VO overshoot is exactly 10% (not > 10%)."""
        segments = [self._make_segment(10.0)]
        vo_durations = [11.0]  # exactly 10% over, not > 1.1x

        warnings = recompute_segment_budgets(segments, vo_durations)

        assert segments[0].target_duration == 11.0
        assert warnings == []

    def test_vo_matches_target_no_change(self):
        """When VO matches target, durations stay as-is."""
        segments = [self._make_segment(15.0), self._make_segment(15.0)]
        vo_durations = [15.0, 15.0]

        warnings = recompute_segment_budgets(segments, vo_durations)

        assert segments[0].target_duration == 15.0
        assert segments[1].target_duration == 15.0
        assert warnings == []

    def test_vo_shorter_than_target_uses_vo(self):
        """When VO is shorter, segment budgets still use VO durations (real audio length)."""
        segments = [self._make_segment(15.0), self._make_segment(15.0)]
        vo_durations = [12.0, 11.0]

        warnings = recompute_segment_budgets(segments, vo_durations)

        assert segments[0].target_duration == 12.0
        assert segments[1].target_duration == 11.0

    def test_mismatched_lengths_raises(self):
        """Segments and VO durations must have same length."""
        segments = [self._make_segment(10.0)]
        vo_durations = [10.0, 10.0]

        with pytest.raises(ValueError, match="length mismatch"):
            recompute_segment_budgets(segments, vo_durations)
