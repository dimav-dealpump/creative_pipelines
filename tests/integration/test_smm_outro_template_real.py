"""Real-ffmpeg smoke for the outro_template (2026-05-11 redesign).

Gated `RUN_FFMPEG=1`. Renders a fixture brief that includes an outro,
then inspects the final outro frame for residual chroma-green pixels.
A green-free final frame is evidence that:

- The clothes/quiz video inputs reached ffmpeg via `-itsoffset`.
- The chromakey filter applied to the quiz layer at render time.
- The speaker overlay sits ABOVE the chroma'd quiz overlay in z-order
  (so any residual green on the quiz cutout edges is covered by the
  speaker for the part of the frame the speaker occupies).

The smoke does NOT assert pixel-exact composition; that's covered by
the snapshot tests on the filter_complex string. This is purely a
runtime correctness check.
"""
from __future__ import annotations

import os
import subprocess
from pathlib import Path

import pytest


pytestmark = pytest.mark.skipif(
    os.getenv("RUN_FFMPEG") != "1",
    reason="real-ffmpeg outro_template smoke; set RUN_FFMPEG=1 to enable",
)

FIX = Path(__file__).resolve().parent.parent / "fixtures" / "smm"
REPO_ROOT = Path(__file__).resolve().parent.parent.parent


def _count_green_pixels(png: Path, *, step: int = 8) -> int:
    """Sample-count fully-saturated green pixels (r<100, g>200, b<100).

    Sampling every `step`th pixel keeps this cheap for 1080x1920 frames.
    """
    from PIL import Image
    img = Image.open(png).convert("RGB")
    pixels = img.load()
    w, h = img.size
    count = 0
    for y in range(0, h, step):
        for x in range(0, w, step):
            r, g, b = pixels[x, y]
            if g > 200 and r < 100 and b < 100:
                count += 1
    return count


def test_outro_template_render_has_no_green_residue(tmp_path):
    """End-to-end render of the demo brief — chroma-green must be absent
    from any sampled frame in the outro window.
    """
    brief_path = REPO_ROOT / "assets" / "smm" / "tmp" / "demo_run" / "brief.yaml"
    if not brief_path.exists():
        pytest.skip(f"demo brief not on disk: {brief_path}")
    clothes = REPO_ROOT / "assets" / "smm" / "endcard_clothes.mp4"
    quiz = REPO_ROOT / "assets" / "smm" / "endcard_quiz.mp4"
    if not (clothes.exists() and quiz.exists()):
        pytest.skip("split ШАБЛОН clips not on disk; run the asset prep first")

    from smm.render_pipeline import render_brief
    out_mp4 = tmp_path / "smoke.mp4"
    render_brief(brief_path, out_mp4, rebuild_overlays=True, legacy_rng=True)
    assert out_mp4.exists() and out_mp4.stat().st_size > 0

    # Sample 3 frames near the end (likely in the outro window).
    for offset_s in (0.1, 1.0, 2.0):
        frame = tmp_path / f"frame_{offset_s}.png"
        subprocess.run(
            ["ffmpeg", "-y", "-sseof", f"-{offset_s}",
             "-i", str(out_mp4), "-vframes", "1", str(frame)],
            check=True, capture_output=True,
        )
        green = _count_green_pixels(frame)
        # Allow a tiny tolerance for chromakey-edge sub-pixel artifacts.
        # The quiz overlay is ~22% of canvas; the speaker covers the central
        # region. After chromakey there should be no large green regions.
        assert green < 50, (
            f"frame at -{offset_s}s has {green} green pixels — chromakey may "
            f"have failed or speaker layer is below quiz instead of above"
        )
