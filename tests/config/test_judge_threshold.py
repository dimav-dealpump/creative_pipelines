"""Tests for Settings.judge_review_threshold (Phase 2c)."""
from __future__ import annotations

import pytest

from src.config import Settings


class TestJudgeReviewThreshold:
    def test_default_is_0_65(self):
        s = Settings()
        assert s.judge_review_threshold == 0.65

    def test_accepts_custom_value(self):
        s = Settings(judge_review_threshold=0.75)
        assert s.judge_review_threshold == 0.75

    def test_zero_is_valid(self):
        s = Settings(judge_review_threshold=0.0)
        assert s.judge_review_threshold == 0.0

    def test_one_is_valid(self):
        s = Settings(judge_review_threshold=1.0)
        assert s.judge_review_threshold == 1.0
