from __future__ import annotations

import json
import logging
import subprocess
import time
from dataclasses import dataclass, field
from pathlib import Path

from src.captions.ass_generator import CaptionGenerator, CaptionStyle
from src.ffmpeg.composer import VideoComposer
from src.ffmpeg.transitions import TransitionEffect
from src.voiceover.elevenlabs_tts import VoiceoverGenerator

logger = logging.getLogger(__name__)


@dataclass
class RenderBrief:
    script_text: str
    clip_paths: list[Path]
    voice_id: str = "default"
    caption_style: CaptionStyle = field(default_factory=CaptionStyle)
    resolution: tuple[int, int] = (1080, 1920)
    transition: TransitionEffect | None = None
    output_path: Path = Path("output/final.mp4")


@dataclass
class RenderResult:
    output_path: Path
    duration: float
    voiceover_cost: float
    render_time_seconds: float


def _probe_duration(path: Path) -> float:
    """Get media duration in seconds via ffprobe."""
    result = subprocess.run(
        [
            "ffprobe", "-v", "quiet",
            "-print_format", "json",
            "-show_format", str(path),
        ],
        capture_output=True, text=True,
    )
    if result.returncode != 0:
        raise RuntimeError(f"ffprobe failed for {path}: {result.stderr}")
    data = json.loads(result.stdout)
    return float(data["format"]["duration"])


class Stage1Pipeline:
    def __init__(
        self,
        composer: VideoComposer | None = None,
        voiceover: VoiceoverGenerator | None = None,
        captions: CaptionGenerator | None = None,
    ) -> None:
        self.composer = composer or VideoComposer()
        self.voiceover = voiceover or VoiceoverGenerator()
        self.captions = captions or CaptionGenerator()
