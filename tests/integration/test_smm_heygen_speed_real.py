"""FB2: real-API smoke that HeyGen's `speed` field actually shortens output.

Gated by RUN_EXTERNAL=1 + HEYGEN_API_KEY env var. Skipped by default.
"""
from __future__ import annotations

import os
from pathlib import Path

import pytest

requires_external = pytest.mark.skipif(
    os.environ.get("RUN_EXTERNAL") != "1" or not os.environ.get("HEYGEN_API_KEY"),
    reason="RUN_EXTERNAL=1 + HEYGEN_API_KEY required",
)


@requires_external
def test_heygen_speed_actually_speeds_audio(tmp_path):
    """speed=1.15 should produce a video ~13% shorter than speed=1.0 for the same script.

    Uses a short script (~5s baseline) so the test runs in ~3 minutes total
    (2 HeyGen renders × ~90s each). Tolerance ±5% to absorb HeyGen's
    natural output-length jitter.
    """
    from smm.heygen.client import render
    from smm.heygen.defaults import DEFAULT_AVATAR_ID, DEFAULT_VOICE_ID

    if not (DEFAULT_AVATAR_ID and DEFAULT_VOICE_ID):
        pytest.skip("DEFAULT_AVATAR_ID / DEFAULT_VOICE_ID not configured")

    script = "Red and black look bold and elegant together."

    base = render(script, DEFAULT_AVATAR_ID, DEFAULT_VOICE_ID, tmp_path / "base")
    fast = render(script, DEFAULT_AVATAR_ID, DEFAULT_VOICE_ID, tmp_path / "fast",
                  speed=1.15)

    ratio = fast.duration_s / base.duration_s
    # Expected ~0.87 (1/1.15). Allow ±5% = [0.83, 0.91].
    assert 0.83 <= ratio <= 0.91, (
        f"speed=1.15 produced fast/base ratio={ratio:.3f}, expected ~0.87. "
        f"If avatar_iv engine: HeyGen likely ignored speed; switch to "
        f"TrimConfig.audio_speedup as the fallback."
    )
