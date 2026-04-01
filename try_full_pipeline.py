"""End-to-end manual test: compose 2 clips with a transition, generate voiceover, burn subtitles."""
import logging
import subprocess
import tempfile
from pathlib import Path

from src.captions.ass_generator import CaptionGenerator, CaptionStyle
from src.ffmpeg.composer import VideoComposer
from src.ffmpeg.transitions import TransitionEffect, TransitionType
from src.config import settings
from src.voiceover.elevenlabs_tts import VoiceoverGenerator

logging.basicConfig(level=logging.INFO, format="%(name)s | %(message)s")
logger = logging.getLogger(__name__)

SCRIPT_TEXT = (
    "Black Friday deals are here. "
    "Grab your phone and shop the best discounts before they're gone."
)

OUTPUT_DIR = Path("output")
OUTPUT_DIR.mkdir(exist_ok=True)


def trim_clip(src: Path, dst: Path, duration: float = 5.0) -> Path:
    """Trim a clip to the first N seconds."""
    result = subprocess.run(
        [
            "ffmpeg", "-y", "-i", str(src),
            "-t", str(duration),
            "-c", "copy",
            str(dst),
        ],
        capture_output=True, text=True,
    )
    if result.returncode != 0:
        raise RuntimeError(f"Trim failed: {result.stderr}")
    return dst


def overlay_audio(video: Path, audio: Path, output: Path) -> Path:
    """Overlay voiceover audio onto video (video has no audio after xfade)."""
    result = subprocess.run(
        [
            "ffmpeg", "-y",
            "-i", str(video),
            "-i", str(audio),
            "-c:v", "copy",
            "-c:a", "aac", "-ar", "44100",
            "-shortest",
            str(output),
        ],
        capture_output=True, text=True,
    )
    if result.returncode != 0:
        raise RuntimeError(f"Audio overlay failed: {result.stderr}")
    return output


def burn_subtitles(video: Path, ass_path: Path, output: Path) -> Path:
    """Burn ASS subtitles into video using ffmpeg's ass filter."""
    result = subprocess.run(
        [
            "ffmpeg", "-y",
            "-i", str(video),
            "-vf", f"ass={ass_path}",
            "-c:v", "libx264", "-preset", "medium", "-crf", "23",
            "-c:a", "copy",
            str(output),
        ],
        capture_output=True, text=True,
    )
    if result.returncode != 0:
        raise RuntimeError(f"Subtitle burn failed: {result.stderr}")
    return output


def main() -> None:
    clips_dir = Path("assets")
    clip_files = sorted(clips_dir.glob("*.mp4"))[:2]
    if len(clip_files) < 2:
        raise RuntimeError(f"Need at least 2 mp4 clips in assets/, found {len(clip_files)}")

    print(f"Using clips: {[c.name for c in clip_files]}")

    # 1. Trim clips to ~5s each
    with tempfile.TemporaryDirectory() as tmp:
        tmp_dir = Path(tmp)
        trimmed = []
        for i, clip in enumerate(clip_files):
            dst = tmp_dir / f"trimmed_{i}.mp4"
            trim_clip(clip, dst, duration=5.0)
            trimmed.append(dst)
            logger.info("Trimmed %s -> %.0fs", clip.name, 5.0)

        # 2. Compose with a fade transition
        composed = OUTPUT_DIR / "composed.mp4"
        composer = VideoComposer()
        transition = TransitionEffect(name=TransitionType.FADE, duration=1.0)
        composer.compose(trimmed, composed, transitions=transition)
        logger.info("Composed video: %s (%.1f MB)", composed, composed.stat().st_size / 1024 / 1024)

    # 3. Generate voiceover via ElevenLabs API
    print(f"\nGenerating voiceover for: \"{SCRIPT_TEXT}\"")
    tts = VoiceoverGenerator()
    cost = tts.estimate_cost(SCRIPT_TEXT)
    print(f"Estimated cost: ${cost:.4f}")

    vo_result = tts.generate(
        text=SCRIPT_TEXT,
        voice_id=settings.elevenlabs_voice_id,
        output_path=OUTPUT_DIR / "voiceover.mp3",
    )
    print(f"Voiceover: {vo_result.audio_path} ({vo_result.duration_seconds:.2f}s)")
    print(f"Word timestamps ({len(vo_result.word_timestamps)} words):")
    for wt in vo_result.word_timestamps:
        print(f"  {wt.start_ms:6d}ms - {wt.end_ms:6d}ms : \"{wt.word}\"")

    # 4. Overlay voiceover onto composed video
    final = OUTPUT_DIR / "final_with_voiceover.mp4"
    overlay_audio(composed, vo_result.audio_path, final)

    size_mb = final.stat().st_size / 1024 / 1024
    print(f"\nFinal (no subs): {final} ({size_mb:.1f} MB)")

    # 5. Generate ASS subtitles from word timestamps
    caption_gen = CaptionGenerator()
    ass_content = caption_gen.generate(
        vo_result.word_timestamps,
        style=CaptionStyle.WORD_HIGHLIGHT,
    )
    ass_path = OUTPUT_DIR / "captions.ass"
    caption_gen.save(ass_content, ass_path)
    print(f"\nSubtitles: {ass_path}")

    # 6. Burn subtitles onto video with voiceover
    final_subs = OUTPUT_DIR / "final_with_subtitles.mp4"
    burn_subtitles(final, ass_path, final_subs)

    size_mb = final_subs.stat().st_size / 1024 / 1024
    print(f"Final (with subs): {final_subs} ({size_mb:.1f} MB)")
    print("Done! Open both files to compare.")


if __name__ == "__main__":
    main()
