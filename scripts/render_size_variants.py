"""Render the same brief at four model-row size profiles for visual A/B (FB4).

Output:
    tmp/size_variants/profile_<name>/reel.mp4

Profiles:
    current        — slot_w=460  slot_h=700  overlap=0.35  y_offset=60   (current default)
    bigger-tighter — slot_w=520  slot_h=780  overlap=0.45  y_offset=40
    max-canvas     — slot_w=480  slot_h=720  overlap=0.45  y_offset=40
    no-crop        — slot_w=360  slot_h=540  overlap=0.40  y_offset=40

Usage:
    python scripts/render_size_variants.py path/to/brief.yaml
    open tmp/size_variants/profile_*/reel.mp4

After picking a profile visually, bump src/smm/brief.py ModelRowConfig defaults
to the chosen values + commit on the same branch.
"""
from __future__ import annotations

import argparse
import sys
from copy import deepcopy
from pathlib import Path

# Allow running from repo root without install
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from smm.brief import load_brief, save_brief
from smm.render_pipeline import render_brief

PROFILES: dict[str, dict] = {
    "current":        {"slot_w": 460, "slot_h": 700, "overlap": 0.35, "y_offset": 60},
    "bigger-tighter": {"slot_w": 520, "slot_h": 780, "overlap": 0.45, "y_offset": 40},
    "max-canvas":     {"slot_w": 480, "slot_h": 720, "overlap": 0.45, "y_offset": 40},
    "no-crop":        {"slot_w": 360, "slot_h": 540, "overlap": 0.40, "y_offset": 40},
}


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("brief", type=Path, help="Path to brief.yaml to re-render")
    p.add_argument(
        "--out-root", type=Path, default=Path("tmp/size_variants"),
        help="Output directory root (one subfolder per profile)",
    )
    args = p.parse_args()

    base_brief = load_brief(args.brief)

    for i, (name, dims) in enumerate(PROFILES.items(), start=1):
        variant = deepcopy(base_brief)
        variant.compositor.model_row.slot_w = dims["slot_w"]
        variant.compositor.model_row.slot_h = dims["slot_h"]
        variant.compositor.model_row.overlap = dims["overlap"]
        variant.compositor.model_row.y_offset = dims["y_offset"]

        out_dir = args.out_root / f"profile_{name}"
        out_dir.mkdir(parents=True, exist_ok=True)
        variant_brief_path = out_dir / "brief.yaml"
        save_brief(variant, variant_brief_path)

        # Force-rebuild overlays so each profile renders its own caption_y / row geometry.
        out_mp4 = out_dir / "reel.mp4"
        print(f"[render_size_variants] [{i}/{len(PROFILES)}] {name}: {dims}  →  {out_mp4}")
        render_brief(
            brief_path=variant_brief_path,
            out_path=out_mp4,
            rebuild_matte=False,
            rebuild_overlays=True,
        )

    print(f"\nDone. Open variants:\n  open {args.out_root}/profile_*/reel.mp4")
    return 0


if __name__ == "__main__":
    sys.exit(main())
