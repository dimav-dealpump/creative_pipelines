"""Unit tests for _judge_score_badge — no Streamlit import needed."""
from __future__ import annotations

import pytest


def _import_badge():
    from src.ui.views.step3_helpers import _judge_score_badge
    return _judge_score_badge


class TestJudgeScoreBadge:
    def test_none_returns_gray(self):
        badge = _import_badge()
        label, color = badge(None)
        assert label == "no judge"
        assert color == "gray"

    def test_green_at_0_90(self):
        badge = _import_badge()
        label, color = badge(0.90)
        assert color == "green"
        assert label == "0.90"

    def test_orange_at_0_72(self):
        badge = _import_badge()
        label, color = badge(0.72)
        assert color == "orange"
        assert label == "0.72"

    def test_red_at_0_55(self):
        badge = _import_badge()
        label, color = badge(0.55)
        assert color == "red"
        assert label == "0.55"

    def test_boundary_0_65_is_orange(self):
        badge = _import_badge()
        label, color = badge(0.65)
        assert color == "orange"
        assert label == "0.65"

    def test_custom_threshold_makes_0_67_red(self):
        badge = _import_badge()
        label, color = badge(0.67, threshold=0.70)
        assert color == "red"
        assert label == "0.67"
