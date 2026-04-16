"""Tests for transition_utils, focusing on intra-shot transition suppression."""
from unittest.mock import MagicMock

import pytest

from src.ffmpeg.transitions import TransitionEffect, TransitionType
from src.pipeline.transition_utils import (
    suppress_intra_shot_transitions,
    calculate_transition_overlap,
)
from src.pipeline.shot_planner import Shot


def _make_transition(name=TransitionType.DISSOLVE, duration=0.5):
    return TransitionEffect(name=name, duration=duration)


def _make_segment_assets(shot_pattern):
    """Build a mock SegmentAssets with the given shot pattern.

    shot_pattern: list of ints, e.g. [0, 0, 1] means clip0 and clip1 share
    shot 0, clip2 is shot 1.
    """
    shots = {}
    for idx in set(shot_pattern):
        shots[idx] = Shot(
            index=idx, start_sec=0.0, end_sec=1.0,
            narration_excerpt="x", visual_queries=["q"],
        )
    sa = MagicMock()
    sa.shots = [shots[i] for i in shot_pattern]
    sa.assets = [MagicMock() for _ in shot_pattern]
    return sa


def test_suppress_none_transitions_returns_none():
    assert suppress_intra_shot_transitions(None, []) is None


def test_suppress_no_multi_clip_shots():
    """All clips are distinct shots — no transitions suppressed."""
    sa = _make_segment_assets([0, 1, 2])
    transitions = [_make_transition(), _make_transition()]
    result = suppress_intra_shot_transitions(transitions, [sa])
    assert all(t.name == TransitionType.DISSOLVE for t in result)


def test_suppress_intra_shot_fill_clips():
    """Two clips share shot 0 — transition between them should be NONE."""
    sa = _make_segment_assets([0, 0, 1])
    transitions = [_make_transition(), _make_transition()]
    result = suppress_intra_shot_transitions(transitions, [sa])
    assert result[0].name == TransitionType.NONE
    assert result[0].duration == 0.1
    assert result[1].name == TransitionType.DISSOLVE


def test_suppress_multiple_fill_clips():
    """Three clips share shot 0 — two intra-shot transitions suppressed."""
    sa = _make_segment_assets([0, 0, 0, 1])
    transitions = [_make_transition(), _make_transition(), _make_transition()]
    result = suppress_intra_shot_transitions(transitions, [sa])
    assert result[0].name == TransitionType.NONE
    assert result[1].name == TransitionType.NONE
    assert result[2].name == TransitionType.DISSOLVE


def test_suppress_across_segments():
    """Multi-clip shots in separate segments."""
    sa1 = _make_segment_assets([0, 0])  # 2 clips, same shot
    sa2 = _make_segment_assets([0, 1])  # 2 clips, different shots
    # 4 clips total → 3 transitions
    transitions = [_make_transition(), _make_transition(), _make_transition()]
    result = suppress_intra_shot_transitions(transitions, [sa1, sa2])
    # Transition 0: within sa1 (same shot) → NONE
    assert result[0].name == TransitionType.NONE
    # Transition 1: between sa1 and sa2 (different segments/shots) → kept
    assert result[1].name == TransitionType.DISSOLVE
    # Transition 2: within sa2 (different shots) → kept
    assert result[2].name == TransitionType.DISSOLVE


def test_overlap_reduced_by_suppression():
    """Suppressed transitions reduce calculated overlap."""
    sa = _make_segment_assets([0, 0, 1])
    transitions = [_make_transition(duration=0.5), _make_transition(duration=0.5)]
    # Before suppression: 1.0s overlap
    assert calculate_transition_overlap(transitions) == pytest.approx(1.0)
    suppress_intra_shot_transitions(transitions, [sa])
    # After suppression: 0.5s overlap (only shot boundary transition)
    assert calculate_transition_overlap(transitions) == pytest.approx(0.5)


def test_no_shots_attribute():
    """Segments without shots (fast tier) — no suppression."""
    sa = MagicMock()
    sa.shots = None
    sa.assets = [MagicMock(), MagicMock(), MagicMock()]
    transitions = [_make_transition(), _make_transition()]
    result = suppress_intra_shot_transitions(transitions, [sa])
    assert all(t.name == TransitionType.DISSOLVE for t in result)
