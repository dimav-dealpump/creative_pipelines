from __future__ import annotations

import json
import logging
import subprocess
import time
from dataclasses import dataclass, field
from pathlib import Path

from src.captions.ass_generator import CaptionGenerator, CaptionStyle
from src.pipeline.intermediates import save_intermediate, load_intermediate
from src.ffmpeg.audio_mixer import AudioMixer
from src.ffmpeg.music_mixer import BackgroundMusicMixer
from src.ffmpeg.composer import VideoComposer
from src.ffmpeg.transitions import TransitionEffect
from src.voiceover.elevenlabs_tts import VoiceoverGenerator, VoiceoverResult, WordTimestamp

logger = logging.getLogger(__name__)


@dataclass
class RenderBrief:
    script_text: str
    clip_paths: list[Path]
    voice_id: str = "default"
    tts_model: str = "eleven_v3"
    caption_style: CaptionStyle = field(default_factory=CaptionStyle)
    resolution: tuple[int, int] = (1080, 1920)
    transitions: list[TransitionEffect] | None = None
    output_path: Path = Path("output/final.mp4")
    sfx_paths: list[Path] | None = None
    keep_clip_audio: bool = False
    voiceover_path: Path | None = None
    word_timestamps: list[WordTimestamp] | None = None
    background_music_path: Path | None = None
    music_volume: float = 0.2
    music_fade_in: float = 2.0
    music_fade_out: float = 2.0
    music_loop: bool = True
    music_duck: bool = True
    music_trim_start: float = 0.0
    music_trim_end: float | None = None


@dataclass
class RenderResult:
    output_path: Path
    duration: float
    voiceover_cost: float
    render_time_seconds: float
    intermediate_id: str | None = None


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
        audio_mixer: AudioMixer | None = None,
        music_mixer: BackgroundMusicMixer | None = None,
    ) -> None:
        self.composer = composer or VideoComposer()
        self.voiceover = voiceover or VoiceoverGenerator()
        self.captions = captions or CaptionGenerator()
        self.audio_mixer = audio_mixer or AudioMixer()
        self.music_mixer = music_mixer or BackgroundMusicMixer()

    def _mix_audio_with_existing(
        self, video: Path, voiceover: Path, output: Path,
    ) -> Path:
        """Mix voiceover audio with video that already has an audio track.

        Uses amix to combine the existing audio (transition SFX / clip audio)
        with the voiceover, then maps the result onto the video.  When the
        voiceover is longer than the video, the last frame is held via tpad.
        """
        video_dur = _probe_duration(video)
        vo_dur = _probe_duration(voiceover)

        if vo_dur > video_dur:
            # Add 0.5s buffer — ffprobe durations can be slightly off
            pad_dur = vo_dur - video_dur + 0.5
            logger.info(
                "Voiceover (%.1fs) longer than video (%.1fs) — padding video by %.1fs",
                vo_dur, video_dur, pad_dur,
            )
            filter_complex = (
                f"[0:v]tpad=stop_mode=clone:stop_duration={pad_dur:.3f}[vpad];"
                f"[0:a][1:a]amix=inputs=2:duration=longest[aout]"
            )
            cmd = [
                "ffmpeg", "-y",
                "-i", str(video),
                "-i", str(voiceover),
                "-filter_complex", filter_complex,
                "-map", "[vpad]",
                "-map", "[aout]",
                "-c:v", "libx264", "-preset", "medium", "-crf", "23",
                "-pix_fmt", "yuv420p",
                "-c:a", "aac", "-ar", "44100",
                str(output),
            ]
        else:
            cmd = [
                "ffmpeg", "-y",
                "-i", str(video),
                "-i", str(voiceover),
                "-filter_complex", "[0:a][1:a]amix=inputs=2:duration=longest[aout]",
                "-map", "0:v",
                "-map", "[aout]",
                "-c:v", "copy",
                "-c:a", "aac", "-ar", "44100",
                str(output),
            ]

        result = subprocess.run(cmd, capture_output=True, text=True)
        if result.returncode != 0:
            raise RuntimeError(f"Audio mix with existing failed: {result.stderr}")
        logger.info("Mixed voiceover with transition audio -> %s", output)
        return output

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
        tmp_transition_audio = out_dir / "_tmp_transition_audio.mp4"
        tmp_voiceover = out_dir / "_tmp_voiceover.mp3"
        tmp_ass = out_dir / "_tmp_captions.ass"
        tmp_mixed = out_dir / "_tmp_mixed.mp4"
        tmp_music_mixed = out_dir / "_tmp_music_mixed.mp3"
        tmp_files = [tmp_composed, tmp_transition_audio, tmp_voiceover, tmp_ass, tmp_mixed, tmp_music_mixed]

        try:
            self._run_step("compose", lambda: self.composer.compose(
                brief.clip_paths, tmp_composed,
                resolution=brief.resolution,
                transitions=brief.transitions,
            ))
            composed_dur = _probe_duration(tmp_composed)
            logger.info("Composed video duration: %.2fs", composed_dur)

            # Transition audio (SFX + optional clip audio crossfade)
            has_transition_audio = (
                brief.sfx_paths is not None or brief.keep_clip_audio
            )
            if has_transition_audio and brief.transitions is not None:
                clip_durations = [
                    _probe_duration(clip) for clip in brief.clip_paths
                ]

                self._run_step("transition_audio", lambda: self.audio_mixer.mix_transition_audio(
                    video=tmp_composed,
                    clip_paths=brief.clip_paths,
                    transitions=brief.transitions,
                    clip_durations=clip_durations,
                    output=tmp_transition_audio,
                    sfx_paths=brief.sfx_paths,
                    keep_clip_audio=brief.keep_clip_audio,
                ))
                video_for_mix = tmp_transition_audio
                trans_dur = _probe_duration(tmp_transition_audio)
                if composed_dur - trans_dur > 0.1:
                    logger.warning(
                        "Transition audio mix lost %.2fs of video (%.2fs -> %.2fs)",
                        composed_dur - trans_dur, composed_dur, trans_dur,
                    )
            else:
                video_for_mix = tmp_composed

            # Voiceover — use pre-generated if provided, otherwise generate
            if brief.voiceover_path is not None and brief.word_timestamps is not None:
                logger.info("Using pre-generated voiceover: %s", brief.voiceover_path)

                vo_result = VoiceoverResult(
                    audio_path=brief.voiceover_path,
                    duration_seconds=0.0,
                    word_timestamps=brief.word_timestamps,
                )
            else:
                vo_result = self._run_step("voiceover", lambda: self.voiceover.generate(
                    text=brief.script_text,
                    voice_id=brief.voice_id,
                    output_path=tmp_voiceover,
                    model_id=brief.tts_model,
                ))

            # Background music mixing — combine voiceover with music track
            audio_for_mix = vo_result.audio_path
            if brief.background_music_path is not None and brief.music_volume > 0:
                self._run_step("music_mix", lambda: self.music_mixer.mix_music_with_voiceover(
                    voiceover=vo_result.audio_path,
                    music=brief.background_music_path,
                    output=tmp_music_mixed,
                    volume=brief.music_volume,
                    duck=brief.music_duck,
                    loop=brief.music_loop,
                    fade_in=brief.music_fade_in,
                    fade_out=brief.music_fade_out,
                    trim_start=brief.music_trim_start,
                    trim_end=brief.music_trim_end,
                ))
                audio_for_mix = tmp_music_mixed

            self._run_step("captions", lambda: self.captions.save(
                self.captions.generate(vo_result.word_timestamps, style=brief.caption_style),
                tmp_ass,
            ))

            if has_transition_audio and brief.transitions is not None:
                # Video already has transition audio — mix voiceover on top
                self._run_step("mix_audio", lambda: self._mix_audio_with_existing(
                    video_for_mix, audio_for_mix, tmp_mixed,
                ))
            else:
                self._run_step("mix_audio", lambda: self.composer.mix_audio(
                    video_for_mix, audio_for_mix, tmp_mixed,
                ))

            # Log final mixed duration for diagnostics
            if tmp_mixed.exists():
                mixed_dur = _probe_duration(tmp_mixed)
                vo_dur = _probe_duration(audio_for_mix)
                logger.info(
                    "After audio mix: video=%.2fs, voiceover=%.2fs",
                    mixed_dur, vo_dur,
                )
                if mixed_dur < vo_dur - 0.1:
                    logger.warning(
                        "Mixed video (%.2fs) is shorter than voiceover (%.2fs) — "
                        "last frame will freeze for %.2fs!",
                        mixed_dur, vo_dur, vo_dur - mixed_dur,
                    )

            # Save intermediate for caption re-editing (before burn so
            # a failed burn can still be retried via re-edit)
            if tmp_mixed.exists():
                intermediate_id = save_intermediate(
                    pre_caption_video=tmp_mixed,
                    word_timestamps=vo_result.word_timestamps,
                    caption_style=brief.caption_style,
                    output_path=brief.output_path,
                    intermediates_dir=out_dir / ".intermediates",
                    pre_audio_video=video_for_mix,
                    voiceover_audio=vo_result.audio_path,
                )
            else:
                intermediate_id = None
                logger.warning("tmp_mixed not found, skipping intermediate save")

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
                intermediate_id=intermediate_id,
            )
        finally:
            if brief.output_path.exists():
                for f in tmp_files:
                    if f.exists():
                        f.unlink()

    def reburn_captions(
        self,
        intermediate_id: str,
        caption_style: CaptionStyle,
        output_path: Path,
        intermediates_dir: Path = Path("output/.intermediates"),
    ) -> Path:
        """Re-burn captions on a previously rendered video with a new style.

        Loads the pre-caption video and word timestamps from the intermediate
        storage, generates a new ASS file, and burns it onto the video.
        Skips composition, TTS, and audio mixing entirely.
        """
        data = load_intermediate(intermediate_id, intermediates_dir)
        pre_caption_video = data["pre_caption_video"]
        word_timestamps = data["word_timestamps"]

        # Generate new ASS content
        ass_content = self.captions.generate(word_timestamps, style=caption_style)
        tmp_ass = output_path.parent / f"_tmp_reburn_{intermediate_id}.ass"

        try:
            self.captions.save(ass_content, tmp_ass)
            self.composer.burn_subtitles(pre_caption_video, tmp_ass, output_path)
        finally:
            if tmp_ass.exists():
                tmp_ass.unlink()

        logger.info("Re-burned captions with new style -> %s", output_path)
        return output_path

    def remux_music(
        self,
        intermediate_id: str,
        music_path: Path | None,
        music_volume: float,
        music_duck: bool,
        music_loop: bool,
        music_fade_in: float,
        music_fade_out: float,
        music_trim_start: float,
        music_trim_end: float | None,
        caption_style: CaptionStyle,
        output_path: Path,
        intermediates_dir: Path = Path("output/.intermediates"),
    ) -> Path:
        """Re-mux music on a previously rendered video.

        Loads pre-audio video and voiceover from intermediate, mixes new music,
        re-burns captions, and writes to output_path.
        """
        inter = load_intermediate(intermediate_id, intermediates_dir)
        pre_audio_video = inter["pre_audio_video"]
        voiceover_audio = inter["voiceover_audio"]
        word_timestamps = inter["word_timestamps"]

        if pre_audio_video is None or not pre_audio_video.exists():
            raise FileNotFoundError(
                f"Pre-audio video not found in intermediate {intermediate_id}. "
                "This video was rendered before music re-edit was supported."
            )
        if voiceover_audio is None or not voiceover_audio.exists():
            raise FileNotFoundError(
                f"Voiceover audio not found in intermediate {intermediate_id}."
            )

        out_dir = output_path.parent
        tmp_music_mixed = out_dir / "_tmp_remux_music.mp3"
        tmp_mixed = out_dir / "_tmp_remux_mixed.mp4"
        tmp_ass = out_dir / "_tmp_remux_captions.ass"

        try:
            if music_path is not None and music_volume > 0:
                self.music_mixer.mix_music_with_voiceover(
                    voiceover=voiceover_audio,
                    music=music_path,
                    output=tmp_music_mixed,
                    volume=music_volume,
                    duck=music_duck,
                    loop=music_loop,
                    fade_in=music_fade_in,
                    fade_out=music_fade_out,
                    trim_start=music_trim_start,
                    trim_end=music_trim_end,
                )
                audio_for_mix = tmp_music_mixed
            else:
                audio_for_mix = voiceover_audio

            self.composer.mix_audio(pre_audio_video, audio_for_mix, tmp_mixed)

            self.captions.save(
                self.captions.generate(word_timestamps, style=caption_style),
                tmp_ass,
            )
            self.composer.burn_subtitles(tmp_mixed, tmp_ass, output_path)

            return output_path
        finally:
            for f in [tmp_music_mixed, tmp_mixed, tmp_ass]:
                if f.exists():
                    f.unlink()
