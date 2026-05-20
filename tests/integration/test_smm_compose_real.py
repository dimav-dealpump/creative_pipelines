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


def _ffprobe_duration(p: Path) -> float:
    out = subprocess.check_output(
        ["ffprobe", "-v", "error", "-show_entries", "format=duration",
         "-of", "default=nw=1:nk=1", str(p)]
    )
    return float(out.strip())


def test_speedup_shrinks_output_duration(tmp_path):
    """speedup=1.5 → output ≈ baseline_duration / 1.5; A/V durations aligned."""
    if not Path("assets/full_sample.mp4").exists():
        pytest.skip("assets/full_sample.mp4 not available; smoke requires it")
    from smm.paths import CUTOUTS_DIR
    cutouts = sorted(p for p in CUTOUTS_DIR.glob("*.png") if not p.stem.startswith("_"))
    if len(cutouts) < 4:
        pytest.skip(f"need ≥4 cutouts in {CUTOUTS_DIR}; got {len(cutouts)}")
    from smm.render_pipeline import render_brief

    base_out = tmp_path / "base.mp4"
    render_brief(FIX / "sample_brief.yaml", base_out,
                 rebuild_overlays=True, legacy_rng=True)
    base_dur = _ffprobe_duration(base_out)

    fast_out = tmp_path / "fast.mp4"
    render_brief(FIX / "sample_brief.yaml", fast_out,
                 rebuild_overlays=True, legacy_rng=True, speedup_override=1.5)
    fast_dur = _ffprobe_duration(fast_out)

    # Output should be ~1.5x shorter (allow 0.3s tolerance for -shortest /
    # frame-boundary rounding). If this fails wide, the spec's optional
    # `-t input_duration/speedup` belt-and-suspenders is required.
    assert abs(fast_dur - base_dur / 1.5) < 0.3, (
        f"base={base_dur:.3f}s fast={fast_dur:.3f}s "
        f"expected≈{base_dur / 1.5:.3f}s"
    )
    # A/V stay aligned: video & audio stream durations within 0.2s.
    streams = _ffprobe_streams(fast_out)
    durs = [float(s["duration"]) for s in streams if "duration" in s]
    assert max(durs) - min(durs) < 0.2, f"A/V drift: {durs}"
