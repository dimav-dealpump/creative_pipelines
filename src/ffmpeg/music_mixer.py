"""Background music mixing — discovery, ducking, looping, fading.

Provides:
1. discover_music() — find MP3 files in a directory.
2. BackgroundMusicMixer — mix background music with voiceover audio,
   applying volume scaling, sidechain ducking, looping, and fade in/out.
"""
from __future__ import annotations

import json
import logging
import math
import subprocess
from pathlib import Path

logger = logging.getLogger(__name__)

# Default music directory — resolved relative to project root
DEFAULT_MUSIC_DIR = Path(__file__).resolve().parent.parent.parent / "assets" / "music"


def discover_music(music_dir: Path = DEFAULT_MUSIC_DIR) -> list[Path]:
    """Return sorted list of .mp3 files in the music directory."""
    if not music_dir.exists():
        return []
    return sorted(music_dir.glob("*.mp3"))


def probe_duration(path: Path) -> float:
    """Get audio/video duration in seconds via ffprobe."""
    cmd = [
        "ffprobe", "-v", "error",
        "-show_entries", "format=duration",
        "-of", "json",
        str(path),
    ]
    result = subprocess.run(cmd, capture_output=True, text=True)
    if result.returncode != 0:
        raise RuntimeError(f"ffprobe failed for {path}: {result.stderr}")
    data = json.loads(result.stdout)
    return float(data["format"]["duration"])


class BackgroundMusicMixer:
    """Mix background music with voiceover audio.

    Applies volume scaling, optional sidechain ducking, looping, and
    fade in/out. Outputs a single audio file combining both tracks.
    """

    def mix_music_with_voiceover(
        self,
        voiceover: Path,
        music: Path,
        output: Path,
        volume: float = 0.2,
        duck: bool = True,
        loop: bool = True,
        fade_in: float = 2.0,
        fade_out: float = 2.0,
        trim_start: float = 0.0,
        trim_end: float | None = None,
    ) -> Path:
        """Mix background music with voiceover, return path to output file."""
        output.parent.mkdir(parents=True, exist_ok=True)

        vo_dur = probe_duration(voiceover)
        if vo_dur <= 0:
            raise ValueError(f"Voiceover has zero or negative duration ({vo_dur}s): {voiceover}")
        music_dur = probe_duration(music)

        if trim_start < 0:
            raise ValueError(f"trim_start must be non-negative, got {trim_start}")
        if trim_end is not None and trim_end <= trim_start:
            raise ValueError(
                f"trim_end ({trim_end}) must be greater than trim_start ({trim_start})"
            )
        if trim_start >= music_dur:
            raise ValueError(
                f"trim_start ({trim_start}s) is past end of music ({music_dur:.1f}s)"
            )

        logger.info(
            "Mixing music: vo=%.1fs, music=%.1fs, volume=%.2f, duck=%s, loop=%s",
            vo_dur, music_dur, volume, duck, loop,
        )

        # Build input args
        input_args: list[str] = ["-y"]

        # Calculate effective trim region
        eff_end = music_dur
        if trim_end is not None:
            if trim_end > music_dur:
                logger.warning(
                    "trim_end (%.1fs) exceeds track duration (%.1fs), clamping",
                    trim_end, music_dur,
                )
            eff_end = min(trim_end, music_dur)
        region_len = eff_end - trim_start

        if trim_start > 0 or trim_end is not None:
            logger.info(
                "Music trim: start=%.1fs, end=%.1fs, region=%.1fs",
                trim_start, eff_end, region_len,
            )

        # Input 0: voiceover (always)
        input_args += ["-i", str(voiceover)]

        # Input 1: music — three cases for trim + loop interaction:
        # (a) No loop needed: use -ss/-t to extract region
        # (b) Loop needed, no trim_end: use -ss + -stream_loop (loops from
        #     start to end of track)
        # (c) Loop needed WITH trim_end: -t and -stream_loop are incompatible
        #     (ffmpeg caps total input to -t, preventing loop iterations).
        #     Use -ss/-t to extract the region, then aloop filter to repeat it.
        needs_loop = loop and region_len < vo_dur
        loop_trimmed_region = needs_loop and trim_end is not None
        music_input_args: list[str] = []
        if trim_start > 0:
            music_input_args += ["-ss", f"{trim_start:.3f}"]
        if trim_end is not None:
            music_input_args += ["-t", f"{region_len:.3f}"]
        if needs_loop and not loop_trimmed_region:
            music_input_args += ["-stream_loop", "-1"]
        music_input_args += ["-i", str(music)]
        input_args += music_input_args

        # Build filter chain for music track [1:a]
        music_filters: list[str] = []

        # When looping a trimmed region, use aloop to repeat the extracted
        # audio. Calculate loop count needed to fill the voiceover duration.
        if loop_trimmed_region:
            loop_count = math.ceil(vo_dur / region_len)
            # aloop: loop=N repeats the audio N additional times (total = N+1)
            sample_count = int(region_len * 44100)
            music_filters.append(
                f"aloop=loop={loop_count}:size={sample_count}"
            )
            music_filters.append("asetpts=PTS-STARTPTS")

        # Trim to voiceover length
        music_filters.append(f"atrim=0:{vo_dur:.3f}")
        music_filters.append("asetpts=PTS-STARTPTS")

        # Volume scaling
        music_filters.append(f"volume={volume:.3f}")

        # Fade in/out — scale proportionally if they overlap
        eff_fade_in = fade_in
        eff_fade_out = fade_out
        if fade_in + fade_out > vo_dur and fade_in + fade_out > 0:
            ratio = vo_dur / (fade_in + fade_out)
            eff_fade_in = fade_in * ratio
            eff_fade_out = fade_out * ratio
            logger.info(
                "Fades (%.1f+%.1f) exceed duration (%.1f) — scaled to %.1f+%.1f",
                fade_in, fade_out, vo_dur, eff_fade_in, eff_fade_out,
            )

        if eff_fade_in > 0:
            music_filters.append(f"afade=t=in:d={eff_fade_in:.3f}")
        if eff_fade_out > 0:
            fade_out_start = max(0, vo_dur - eff_fade_out)
            music_filters.append(f"afade=t=out:st={fade_out_start:.3f}:d={eff_fade_out:.3f}")

        music_chain = ",".join(music_filters)

        if duck:
            # Sidechain compression: voiceover triggers compression on music
            filter_complex = (
                f"[1:a]{music_chain}[music];"
                f"[0:a]asplit=2[vo][sc];"
                f"[music][sc]sidechaincompress="
                f"threshold=0.02:ratio=6:attack=20:release=1000[ducked];"
                f"[vo][ducked]amix=inputs=2:duration=first:dropout_transition=0:normalize=0[out]"
            )
        else:
            filter_complex = (
                f"[1:a]{music_chain}[music];"
                f"[0:a][music]amix=inputs=2:duration=first:dropout_transition=0:normalize=0[out]"
            )

        cmd = [
            "ffmpeg", *input_args,
            "-filter_complex", filter_complex,
            "-map", "[out]",
            "-c:a", "libmp3lame", "-b:a", "128k", "-ar", "44100",
            str(output),
        ]

        logger.debug("Music mix command: %s", " ".join(cmd))
        result = subprocess.run(cmd, capture_output=True, text=True)
        if result.returncode != 0:
            raise RuntimeError(f"Music mix failed: {result.stderr}")

        logger.info("Mixed music with voiceover -> %s", output)
        return output
