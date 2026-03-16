"""Quick manual test: compose the clips in assets/ into a single video."""
from pathlib import Path
from src.ffmpeg.composer import VideoComposer
import logging

logging.basicConfig(level=logging.INFO, format="%(name)s | %(message)s")

clips = sorted(Path("assets").glob("*.mp4"))
print(f"Found {len(clips)} clips: {[c.name for c in clips]}")

composer = VideoComposer()
output = Path("output/merged.mp4")
result = composer.compose(clips, output)
print(f"Done: {result} ({result.stat().st_size / 1024 / 1024:.1f} MB)")
