"""Shared utilities for building per-transition lists from CreativeBrief settings.

Used by both Stage2Pipeline (CLI) and PipelineRunner (Streamlit UI).
"""
from __future__ import annotations

import logging
import random as _random

from src.ffmpeg.transitions import CURATED_TRANSITIONS, TransitionEffect, TransitionType

logger = logging.getLogger(__name__)

# Sentinel that picks a fresh CURATED transition per clip boundary.
RANDOM_TRANSITION = "random"


def build_transitions_list(
    default_transition: str | None,
    default_transition_duration: float,
    transition_overrides: list[dict] | None,
    total_clips: int,
    segment_clip_counts: list[int],
    clip_transition_overrides: list[dict] | None = None,
) -> list[TransitionEffect] | None:
    """Build the full transitions list from default + overrides.

    Returns None if no default transition is set.
    Each segment boundary override maps to the clip boundary between
    the last clip of segment N and the first clip of segment N+1.
    """
    if not default_transition:
        return None

    n_transitions = max(total_clips - 1, 0)
    if n_transitions == 0:
        return None

    if default_transition.lower() == RANDOM_TRANSITION:
        transitions = [
            TransitionEffect(
                name=TransitionType(_random.choice(CURATED_TRANSITIONS)),
                duration=default_transition_duration,
            )
            for _ in range(n_transitions)
        ]
    else:
        tt = TransitionType(default_transition.lower())
        transitions = [
            TransitionEffect(name=tt, duration=default_transition_duration)
            for _ in range(n_transitions)
        ]

    if transition_overrides:
        for ov in transition_overrides:
            seg_boundary_idx = ov["index"]
            clip_idx = segment_boundary_to_clip_index(
                segment_clip_counts, seg_boundary_idx,
            )
            if 0 <= clip_idx < len(transitions):
                ov_tt = TransitionType(ov["transition"].lower())
                transitions[clip_idx] = TransitionEffect(
                    name=ov_tt, duration=default_transition_duration,
                )
            else:
                logger.warning(
                    "Transition override index %d mapped to clip boundary %d "
                    "(out of range 0..%d) — skipping",
                    seg_boundary_idx, clip_idx, n_transitions - 1,
                )

    # Apply per-clip overrides (take precedence over segment overrides)
    if clip_transition_overrides:
        for ov in clip_transition_overrides:
            clip_idx = ov["clip_index"]
            if 0 <= clip_idx < len(transitions):
                ov_tt = TransitionType(ov["transition"].lower())
                transitions[clip_idx] = TransitionEffect(
                    name=ov_tt, duration=default_transition_duration,
                )
            else:
                logger.warning(
                    "Clip transition override index %d out of range 0..%d — skipping",
                    clip_idx, n_transitions - 1,
                )

    return transitions


def segment_boundary_to_clip_index(
    segment_clip_counts: list[int],
    seg_boundary_idx: int,
) -> int:
    """Convert segment boundary index to clip boundary index.

    Segment boundary 0 = between segment 0 and segment 1.
    If segment 0 has 3 clips, that maps to clip boundary index 2
    (between clip 2 and clip 3).
    """
    clip_idx = 0
    for i in range(seg_boundary_idx + 1):
        if i < len(segment_clip_counts):
            clip_idx += segment_clip_counts[i]
    return clip_idx - 1


def suppress_intra_shot_transitions(
    transitions: list[TransitionEffect] | None,
    segment_assets_list: list,
) -> list[TransitionEffect] | None:
    """Set transitions between fill clips of the same shot to NONE (hard cut).

    Multi-clip shots produce extra clip boundaries that should not have
    visual transitions — they're continuation clips covering the same
    narration window.  Only boundaries between distinct shots get a real
    transition.
    """
    if not transitions:
        return transitions

    # Build a flat list of shot identities per clip using (seg_pos, shot.index)
    # — stable across serialization. Clips sharing the same Shot object share
    # the same .index within a segment, so they compare equal and get suppressed.
    shot_ids: list[tuple] = []
    unique_counter = 0
    for seg_pos, sa in enumerate(segment_assets_list):
        if sa.shots:
            for shot in sa.shots:
                shot_ids.append((seg_pos, shot.index))
        else:
            for _ in sa.assets:
                unique_counter -= 1
                shot_ids.append(("no_shot", unique_counter))  # unique per clip, no shots

    # Transition i sits between clip i and clip i+1.
    for i in range(min(len(transitions), len(shot_ids) - 1)):
        if shot_ids[i] == shot_ids[i + 1]:
            transitions[i] = TransitionEffect(
                name=TransitionType.NONE, duration=0.1,
            )

    return transitions


def calculate_transition_overlap(
    transitions: list[TransitionEffect] | None,
) -> float:
    """Sum durations of non-NONE transitions."""
    if not transitions:
        return 0.0
    return sum(
        t.duration for t in transitions
        if t.name != TransitionType.NONE
    )
