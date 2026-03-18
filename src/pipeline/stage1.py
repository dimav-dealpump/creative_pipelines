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

    def _run_step(self, name: str, fn):
        """Run a pipeline step with timing and error wrapping."""
        step_start = time.monotonic()
        try:
            result = fn()
        except Exception as exc:
            raise RuntimeError(f"Stage1 failed at step '{name}'") from exc
        logger.info("%s: %.1fs", name, time.monotonic() - step_start)
        return result

    def render(self, brief: RenderBrief) -> RenderResult:
        """Execute the full Stage 1 pipeline."""
        start_time = time.monotonic()

        # Validate
        if not brief.clip_paths:
            raise ValueError("No clips provided")
        if not brief.script_text:
            raise ValueError("script_text must not be empty")
        for clip in brief.clip_paths:
            if not clip.exists():
                raise ValueError(f"Clip not found: {clip}")

        out_dir = brief.output_path.parent
        out_dir.mkdir(parents=True, exist_ok=True)

        tmp_composed = out_dir / "_tmp_composed.mp4"
        tmp_voiceover = out_dir / "_tmp_voiceover.mp3"
        tmp_ass = out_dir / "_tmp_captions.ass"
        tmp_mixed = out_dir / "_tmp_mixed.mp4"
        tmp_files = [tmp_composed, tmp_voiceover, tmp_ass, tmp_mixed]

        try:
            self._run_step("compose", lambda: self.composer.compose(
                brief.clip_paths, tmp_composed,
                resolution=brief.resolution,
                transitions=brief.transition,
            ))

            vo_result = self._run_step("voiceover", lambda: self.voiceover.generate(
                text=brief.script_text,
                voice_id=brief.voice_id,
                output_path=tmp_voiceover,
            ))

            self._run_step("captions", lambda: self.captions.save(
                self.captions.generate(vo_result.word_timestamps, style=brief.caption_style),
                tmp_ass,
            ))

            self._run_step("mix_audio", lambda: self.composer.mix_audio(
                tmp_composed, vo_result.audio_path, tmp_mixed,
            ))

            self._run_step("burn_subtitles", lambda: self.composer.burn_subtitles(
                tmp_mixed, tmp_ass, brief.output_path,
            ))

            duration = _probe_duration(brief.output_path)
            cost = self.voiceover.estimate_cost(brief.script_text)
            elapsed = time.monotonic() - start_time
            logger.info("total: %.1fs", elapsed)

            return RenderResult(
                output_path=brief.output_path,
                duration=duration,
                voiceover_cost=cost,
                render_time_seconds=elapsed,
            )
        finally:
            if brief.output_path.exists():
                for f in tmp_files:
                    if f.exists():
                        f.unlink()
