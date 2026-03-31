#!/usr/bin/env python3
"""Generate preview GIFs for all ffmpeg xfade transitions.

Creates a short GIF for each TransitionType (excluding NONE) by running
ffmpeg xfade on two solid-color frames. Skips transitions that already
have a GIF in the output directory.

Usage:
    python scripts/generate_transition_gifs.py [--force]
"""
from __future__ import annotations

import argparse
import subprocess
import sys
import tempfile
from pathlib import Path

# Add project root to path so we can import the enum
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src.ffmpeg.transitions import TransitionType

OUTPUT_DIR = Path(__file__).resolve().parent.parent / "src" / "ui" / "static" / "transitions"
DURATION = 1.5  # seconds per source clip
GIF_FPS = 15
GIF_WIDTH = 160  # pixels wide (height auto-scaled)

# Colors: blue → orange
COLOR_A = "0x3B82F6"
COLOR_B = "0xF97316"


def _make_color_clip(path: Path, color: str, duration: float) -> None:
    """Create a solid-color MP4 clip."""
    cmd = [
        "ffmpeg", "-y",
        "-f", "lavfi", "-i",
        f"color=c={color}:size=320x320:duration={duration}:rate=30",
        "-c:v", "libx264", "-pix_fmt", "yuv420p",
        str(path),
    ]
    result = subprocess.run(cmd, capture_output=True, text=True)
    if result.returncode != 0:
        raise RuntimeError(f"Failed to create color clip: {result.stderr}")


def _generate_gif(name: str, clip_a: Path, clip_b: Path, output: Path) -> bool:
    """Generate a single transition GIF. Returns True on success."""
    trans_dur = min(DURATION * 0.8, 1.0)
    offset = DURATION - trans_dur

    cmd = [
        "ffmpeg", "-y",
        "-i", str(clip_a),
        "-i", str(clip_b),
        "-filter_complex",
        f"[0:v][1:v]xfade=transition={name}:duration={trans_dur}:offset={offset},"
        f"fps={GIF_FPS},scale={GIF_WIDTH}:-1:flags=lanczos,"
        f"split[s0][s1];[s0]palettegen[p];[s1][p]paletteuse",
        str(output),
    ]
    result = subprocess.run(cmd, capture_output=True, text=True)
    if result.returncode != 0:
        print(f"  WARN: failed to generate {name}: {result.stderr[:200]}")
        return False
    return True


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate transition preview GIFs")
    parser.add_argument("--force", action="store_true", help="Regenerate all GIFs")
    args = parser.parse_args()

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    transitions = [t for t in TransitionType if t != TransitionType.NONE]
    existing = {p.stem for p in OUTPUT_DIR.glob("*.gif")}

    if not args.force:
        transitions = [t for t in transitions if t.value not in existing]

    if not transitions:
        print("All GIFs up to date, nothing to generate.")
        return

    print(f"Generating {len(transitions)} transition GIFs...")

    with tempfile.TemporaryDirectory() as tmp:
        tmp_path = Path(tmp)
        clip_a = tmp_path / "a.mp4"
        clip_b = tmp_path / "b.mp4"
        _make_color_clip(clip_a, COLOR_A, DURATION)
        _make_color_clip(clip_b, COLOR_B, DURATION)

        success = 0
        for t in transitions:
            gif_path = OUTPUT_DIR / f"{t.value}.gif"
            print(f"  {t.value}...", end=" ", flush=True)
            if _generate_gif(t.value, clip_a, clip_b, gif_path):
                print("OK")
                success += 1
            else:
                print("FAILED")

        print(f"\nDone: {success}/{len(transitions)} GIFs generated in {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
