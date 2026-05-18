"""Format-2 compositor — public surface + constants + filter graph.

WS5 ships compose_reel(): one filter_complex pass that composites the
spliced speaker video, the alpha matte, the WS4 PNG overlays, and burned
captions on cues 4-7 into the final reel.mp4.

Spec: docs/superpowers/specs/2026-05-14-smm-format-2-workstream-5-compositor-orchestrator-design.md
"""
from __future__ import annotations

from smm.format2.compositor import (
    Format2ComposeError,
    NAME_CLIP_SCRIPT,
    PHASE_TIMINGS,
    SPEAKER_PIP_CROP,
)


# ---------------------------------------------------------------------------
# Task 1: constants
# ---------------------------------------------------------------------------

def test_speaker_pip_crop_is_4_int_tuple():
    assert isinstance(SPEAKER_PIP_CROP, tuple)
    assert len(SPEAKER_PIP_CROP) == 4
    for v in SPEAKER_PIP_CROP:
        assert isinstance(v, int) and v >= 0


def test_speaker_pip_crop_aspect_ratio_exact_9_16():
    """Downstream `scale=324:576` and `scale=270:480` both require 9:16 input."""
    _, _, w, h = SPEAKER_PIP_CROP
    assert w * 16 == h * 9, (
        f"SPEAKER_PIP_CROP width:height = {w}:{h} is not exactly 9:16 "
        f"(got {w*16} vs {h*9}). The downstream scale filter does not "
        f"preserve aspect; non-9:16 input distorts the pip."
    )


def test_speaker_pip_crop_fits_inside_canvas():
    x, y, w, h = SPEAKER_PIP_CROP
    assert x + w <= 1080, f"crop right edge {x+w} exceeds canvas 1080"
    assert y + h <= 1920, f"crop bottom edge {y+h} exceeds canvas 1920"


def test_speaker_pip_crop_dims_are_even():
    """libx264 prefers even dimensions; uneven crops can trigger
    'width/height not divisible by 2' encoder warnings."""
    x, y, w, h = SPEAKER_PIP_CROP
    assert w % 2 == 0 and h % 2 == 0, (
        f"crop dimensions ({w},{h}) must be even for libx264"
    )
    assert x % 2 == 0 and y % 2 == 0, (
        f"crop origin ({x},{y}) must be even for libx264"
    )


def test_name_clip_script_has_name_placeholder():
    assert "{name}" in NAME_CLIP_SCRIPT
    rendered = NAME_CLIP_SCRIPT.format(name="Jessica Alba")
    assert "Jessica Alba" in rendered
    assert "summer" in rendered.lower()


def test_format2_compose_error_is_runtime_error():
    assert issubclass(Format2ComposeError, RuntimeError)


def test_phase_timings_has_six_phases():
    assert len(PHASE_TIMINGS) == 6


def test_phase_timings_names_in_order():
    expected = ["collage", "reveal_summer", "reveal_spring",
                "reveal_autumn", "reveal_winter", "fullscreen"]
    assert [p.name for p in PHASE_TIMINGS] == expected


def test_phase_timings_enable_windows_monotonic():
    """Each phase's enable_start <= enable_end and adjacent phases overlap
    by at least 200ms (the crossfade duration).

    Phases that have fade-in AND fade-out margins both extended by CROSSFADE_S
    can overlap by up to 2 × CROSSFADE_S (e.g. reveal_summer → reveal_spring);
    phases where only one side has a margin (e.g. collage → reveal_summer)
    overlap by exactly CROSSFADE_S.  The invariant is:
        CROSSFADE_S <= overlap <= 2 * CROSSFADE_S
    """
    from smm.format2.compositor import CROSSFADE_S

    for p in PHASE_TIMINGS:
        assert p.enable_start <= p.enable_end, p.name
    for prev, curr in zip(PHASE_TIMINGS, PHASE_TIMINGS[1:]):
        # Curr starts BEFORE prev ends — overlap spans the crossfade window.
        if curr.name != "fullscreen":
            overlap = prev.enable_end - curr.enable_start
            assert CROSSFADE_S - 1e-6 <= overlap <= 2 * CROSSFADE_S + 1e-6, (
                f"{prev.name}->{curr.name} overlap = {overlap:.3f} "
                f"(expected {CROSSFADE_S:.2f}..{2*CROSSFADE_S:.2f})"
            )


def test_phase_timings_pip_geometry_consistent_with_overlay_holes():
    """Pip coords must match the WS4 overlay hole positions exactly."""
    from smm.format2.overlays import (
        PIP_HOLE_COLLAGE_X, PIP_HOLE_COLLAGE_Y,
        PIP_HOLE_COLLAGE_W, PIP_HOLE_COLLAGE_H,
        PIP_HOLE_REVEAL_X, PIP_HOLE_REVEAL_Y,
        PIP_HOLE_REVEAL_W, PIP_HOLE_REVEAL_H,
    )
    collage = next(p for p in PHASE_TIMINGS if p.name == "collage")
    assert (collage.pip_x, collage.pip_y) == (PIP_HOLE_COLLAGE_X, PIP_HOLE_COLLAGE_Y)
    assert (collage.pip_scale_w, collage.pip_scale_h) == (PIP_HOLE_COLLAGE_W, PIP_HOLE_COLLAGE_H)
    for season in ("summer", "spring", "autumn", "winter"):
        rev = next(p for p in PHASE_TIMINGS if p.name == f"reveal_{season}")
        assert (rev.pip_x, rev.pip_y) == (PIP_HOLE_REVEAL_X, PIP_HOLE_REVEAL_Y)
        assert (rev.pip_scale_w, rev.pip_scale_h) == (PIP_HOLE_REVEAL_W, PIP_HOLE_REVEAL_H)


def test_phase_timings_fullscreen_has_no_pip():
    full = PHASE_TIMINGS[-1]
    assert full.name == "fullscreen"
    assert full.pip_x is None and full.pip_y is None
    assert full.pip_scale_w is None and full.pip_scale_h is None
    assert full.fade_out_st is None
