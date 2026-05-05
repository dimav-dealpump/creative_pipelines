"""Real-API integration smoke for smm.recolor.

Renders one (red, black) cutout end-to-end through real Gemini + real RVM.
Costs a Gemini image-edit call (a few cents) + ~5 s wall-clock for RVM
weights load + inference.

Gated behind RUN_EXTERNAL=1. Requires:
  - GEMINI_API_KEY in env or PROJECT_ROOT/.env (settings.gemini_api_key)
  - torch + Robust Video Matting weights downloadable via torch.hub
  - At least one source PNG in assets/smm/models/cutouts/ (we use the first)
"""
from __future__ import annotations

import os

import pytest


requires_external = pytest.mark.skipif(
    os.environ.get("RUN_EXTERNAL") != "1",
    reason="set RUN_EXTERNAL=1 to run real Gemini + RVM smoke",
)


@requires_external
def test_recolor_for_segment_real(tmp_path):
    from PIL import Image

    from smm.paths import CUTOUTS_DIR
    from smm.pantone import load_palette
    from smm.recolor import RecolorCache, recolor_for_segment

    sources = sorted(
        p for p in CUTOUTS_DIR.iterdir()
        if p.is_file() and p.name[0].isdigit() and p.suffix.lower() == ".png"
    )
    assert sources, f"no source cutouts in {CUTOUTS_DIR}"

    cache_dir = tmp_path / "recolored_cache"
    palette = load_palette()

    paths = recolor_for_segment(
        "red", "black", 1,
        source_cutouts=sources[:1],  # just the first source — keep cost low
        cache_dir=cache_dir,
        palette={"red": palette["red"], "black": palette["black"]},
    )
    assert len(paths) == 1
    out = paths[0]
    assert out.is_file()
    img = Image.open(out)
    assert img.mode == "RGBA", f"cache invariant violated: PNG mode is {img.mode!r}"
    # Some pixels must be opaque (RVM kept the person)
    alpha = img.split()[3]
    lo, hi = alpha.getextrema()
    assert hi == 255, f"RVM produced no opaque pixels (alpha extrema {lo}..{hi})"
    # Cache row exists and matches
    rows = RecolorCache(cache_dir).load()
    assert len(rows) == 1
    assert rows[0].base == "red" and rows[0].contrast == "black"
    assert rows[0].rematted is True
    print(f"[smoke] wrote recolored cutout: {out} ({out.stat().st_size} bytes)")
