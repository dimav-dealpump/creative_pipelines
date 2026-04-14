"""Tests for PipelineTier enum and Settings computed properties."""
from __future__ import annotations

import pytest

from src.config import PipelineTier, Settings


class TestPipelineTierEnum:
    def test_fast_value(self):
        assert PipelineTier.FAST.value == "fast"

    def test_aligned_value(self):
        assert PipelineTier.ALIGNED.value == "aligned"

    def test_round_trip_fast(self):
        assert PipelineTier("fast") == PipelineTier.FAST

    def test_round_trip_aligned(self):
        assert PipelineTier("aligned") == PipelineTier.ALIGNED

    def test_unknown_string_raises(self):
        with pytest.raises(ValueError):
            PipelineTier("premium")

    def test_is_str_subclass(self):
        assert isinstance(PipelineTier.FAST, str)
        assert PipelineTier.FAST == "fast"


class TestSettingsTierField:
    def test_default_is_fast(self):
        s = Settings()
        assert s.pipeline_tier == PipelineTier.FAST

    def test_fast_disables_shot_planner(self):
        s = Settings(pipeline_tier=PipelineTier.FAST)
        assert s.enable_shot_planner is False

    def test_fast_disables_vision_judge(self):
        s = Settings(pipeline_tier=PipelineTier.FAST)
        assert s.enable_vision_judge is False

    def test_aligned_enables_shot_planner(self):
        s = Settings(pipeline_tier=PipelineTier.ALIGNED)
        assert s.enable_shot_planner is True

    def test_aligned_enables_vision_judge(self):
        s = Settings(pipeline_tier=PipelineTier.ALIGNED)
        assert s.enable_vision_judge is True

    def test_default_settings_both_false(self):
        s = Settings()
        assert s.enable_shot_planner is False
        assert s.enable_vision_judge is False

    def test_tier_accepted_as_string(self):
        s = Settings(pipeline_tier="aligned")
        assert s.pipeline_tier == PipelineTier.ALIGNED
        assert s.enable_shot_planner is True
