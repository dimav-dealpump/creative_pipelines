"""Real-ffmpeg smokes for sub-spec 06b — Phase 1 (alpha-fade byte-equivalence) and Phase 2 (directional transitions).

Gated `RUN_FFMPEG=1`. Renders short fixture briefs through the full
per-element pipeline and asserts mp4 byte-size + stream metadata via ffprobe.
"""
from __future__ import annotations

import os
import subprocess
from pathlib import Path

import pytest


pytestmark = pytest.mark.skipif(
    os.getenv("RUN_FFMPEG") != "1",
    reason="real-ffmpeg compose smoke; set RUN_FFMPEG=1 to enable",
)

FIX = Path(__file__).resolve().parent.parent / "fixtures" / "smm"


def _ffprobe_streams(p: Path) -> list[dict]:
    import json
    out = subprocess.check_output(
        ["ffprobe", "-v", "error", "-print_format", "json", "-show_streams", str(p)]
    )
    return json.loads(out)["streams"]


def test_phase1_compose_renders_with_alpha_fade(tmp_path):
    """Render the sample brief end-to-end with all-alpha-fade transitions.

    Asserts: mp4 produced, contains video + audio streams.
    """
    if not Path("assets/full_sample.mp4").exists():
        pytest.skip("assets/full_sample.mp4 not available; smoke requires it")

    from smm.render_pipeline import render_brief
    out = tmp_path / "phase1.mp4"
    render_brief(
        FIX / "sample_brief.yaml", out,
        rebuild_overlays=True, legacy_rng=True,
    )
    assert out.exists() and out.stat().st_size > 0
    streams = _ffprobe_streams(out)
    kinds = {s["codec_type"] for s in streams}
    assert "video" in kinds and "audio" in kinds


def test_phase2_compose_renders_with_directional_transitions(tmp_path):
    """Render the sample brief with all 4 directional transitions wired in.

    Asserts: mp4 produced, video + audio streams present.
    """
    if not Path("assets/full_sample.mp4").exists():
        pytest.skip("assets/full_sample.mp4 not available; smoke requires it")

    from smm.render_pipeline import render_brief
    # Patch the brief in-place: copy the fixture, mutate transitions.
    src = (FIX / "sample_brief.yaml").read_text()
    src = src.split("compositor:")[0] + (
        "compositor:\n"
        "  transitions:\n"
        "    left_card: slide_left\n"
        "    right_card: slide_right\n"
        "    model_row: slide_down\n"
        "    caption: alpha_fade\n"
        "    segment_boundary: alpha_fade\n"
        "  sfx: { enabled: false }\n"
    )
    bp = tmp_path / "directional.yaml"
    bp.write_text(src)
    out = tmp_path / "phase2.mp4"
    render_brief(bp, out, rebuild_overlays=True, legacy_rng=True)
    assert out.exists() and out.stat().st_size > 0
    streams = _ffprobe_streams(out)
    kinds = {s["codec_type"] for s in streams}
    assert "video" in kinds and "audio" in kinds
