"""Pixel-level md5 baseline for format-2 overlay renderers.

Gated by RUN_PNG_BASELINE=1: Pillow + system fonts are not byte-stable
across machines, so this test only runs when the operator opts in.

`baseline_overlay_md5s.json` ships empty ({}) — populate it locally on the
machine that will run the baseline check, then commit the resulting JSON
in a follow-up if you want byte-stable assertions for that environment.
When the JSON is empty, this test self-skips with a regen instruction.
"""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path

import pytest
from PIL import Image

pytestmark = pytest.mark.skipif(
    os.environ.get("RUN_PNG_BASELINE") != "1",
    reason="set RUN_PNG_BASELINE=1 to run pixel-baseline test",
)

from smm.format2.overlays import render_collage, render_reveal
from smm.format2.seasons import SEASON_ORDER

FIX = Path(__file__).parent / "fixtures" / "smm" / "format2"
BASELINE_PATH = FIX / "baseline_overlay_md5s.json"


def _make_portrait(path: Path, color) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.new("RGB", (512, 512), color).save(path, "PNG")
    return path


def _build_overlays(tmp_path: Path) -> dict[str, Path]:
    palette = {
        "summer": (50, 80, 200),
        "spring": (240, 180, 100),
        "autumn": (180, 80, 30),
        "winter": (20, 20, 80),
    }
    portraits = {
        s: _make_portrait(tmp_path / f"p_{s}.png", c) for s, c in palette.items()
    }
    outputs: dict[str, Path] = {}
    collage = tmp_path / "collage.png"
    render_collage(portraits=portraits, name="Jessica Alba", output_path=collage)
    outputs["collage"] = collage
    for season in SEASON_ORDER:
        out = tmp_path / f"reveal_{season}.png"
        render_reveal(
            portrait_path=portraits[season], season=season, output_path=out,
        )
        outputs[f"reveal_{season}"] = out
    return outputs


def test_overlay_md5_baseline(tmp_path):
    expected = json.loads(BASELINE_PATH.read_text(encoding="utf-8"))
    if not expected:
        pytest.skip(
            f"{BASELINE_PATH.name} is empty; regenerate locally with "
            "RUN_PNG_BASELINE=1 and a one-shot script that hashes "
            "_build_overlays() outputs and writes the JSON."
        )
    outputs = _build_overlays(tmp_path)
    actual = {
        name: hashlib.md5(p.read_bytes()).hexdigest()
        for name, p in outputs.items()
    }
    assert actual == expected
