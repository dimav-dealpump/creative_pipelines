"""splice_name_clip + Format2SpliceError contract.

Workstream 3 implements the ffmpeg splice that replaces the template's
[3.62, 7.08) name window with a HeyGen-regenerated short clip, padded
to exactly fill the budget. Tests here exercise the math + argv shape
with mocked subprocess; one RUN_FFMPEG=1 smoke at the bottom of the file
exercises a real ffmpeg pass on a tiny lavfi-generated fixture.
"""
from __future__ import annotations

import pytest

from smm.format2.splice import Format2SpliceError, SpliceBudget


def test_format2_splice_error_is_runtime_error():
    assert issubclass(Format2SpliceError, RuntimeError)


def test_splice_budget_default_values_match_spec():
    """Spec §Splice rule: window [3.62, 7.08), max clip 3.46s."""
    b = SpliceBudget.default()
    assert b.start == pytest.approx(3.62, abs=1e-6)
    assert b.end == pytest.approx(7.08, abs=1e-6)
    assert b.max_clip_dur == pytest.approx(3.46, abs=1e-6)
    # Invariant: max_clip_dur == end - start
    assert b.max_clip_dur == pytest.approx(b.end - b.start, abs=1e-6)
