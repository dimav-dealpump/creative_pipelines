"""Pixel-level baseline regression test for compose_state.py.

This is the strongest defense against pixel drift (a 1-px caption shift,
a font kerning change, a model-row spacing tweak) that would otherwise
pass all unit-level tests and only surface in the end-to-end mp4 md5.

Gated by RUN_PNG_BASELINE=1 because:
- It depends on combo_overlays/ being freshly rendered (so the test
  doesn't run blindly against stale cache).
- It depends on Pillow + system fonts staying byte-stable; running it
  in CI without environment pinning would produce flaky failures.

To regenerate after an intentional change:
    rm assets/smm/combo_overlays/*.png
    PYTHONPATH=src python -m smm render briefs/full_color_combos.yaml \\
        -o /tmp/.dump.mp4 --rebuild-overlays --legacy-rng
    PYTHONPATH=src python tests/_dump_overlay_md5s.py  # or inline equivalent
"""
import hashlib
import json
import os
from pathlib import Path

import pytest

pytestmark = pytest.mark.skipif(
    os.environ.get("RUN_PNG_BASELINE") != "1",
    reason="set RUN_PNG_BASELINE=1 to run pixel-baseline test",
)

FIX = Path(__file__).parent / "fixtures" / "smm"
OVERLAYS_DIR = Path("assets/smm/combo_overlays")


def test_overlay_md5_baseline():
    """Validates compose_state.py port produces byte-stable PNGs for the
    full-POC brief.

    To run:
        RUN_PNG_BASELINE=1 PYTHONPATH=src pytest tests/test_smm_overlay_baseline.py -v

    Assumes overlays in assets/smm/combo_overlays/ were just rendered with
    --rebuild-overlays --legacy-rng. If they're stale, the test will fail
    with stale data, not with the actual current renderer output.
    """
    expected = json.loads((FIX / "baseline_overlay_md5s.json").read_text())
    actual = {
        p.stem: hashlib.md5(p.read_bytes()).hexdigest()
        for p in sorted(OVERLAYS_DIR.glob("*.png"))
    }
    assert actual == expected, (
        f"Pixel drift detected. {len(set(actual) - set(expected))} states differ.\n"
        f"To regenerate: rm assets/smm/combo_overlays/*.png && "
        f"PYTHONPATH=src python -m smm render briefs/full_color_combos.yaml "
        f"-o /tmp/.dump.mp4 --rebuild-overlays --legacy-rng"
    )
