"""Audio mixing for transitions — SFX overlay, time-stretching, clip audio crossfade.

Handles three audio layers during video transitions:
1. Transition SFX — position pre-made sound effects at transition timestamps.
2. SFX trimming & time-stretching — trim silence, stretch/compress to match
   transition duration (0.5x–2.0x tolerance via ffmpeg atempo filter).
3. Clip audio crossfade — optionally preserve and crossfade original clip audio.

Uses ffmpeg's built-in filters (silenceremove, atempo, adelay, amix, acrossfade)
rather than Python audio libraries, consistent with ADR-001.
"""
from __future__ import annotations

import json
import logging
import subprocess
import sys
from pathlib import Path

from src.ffmpeg.transitions import TransitionEffect, TransitionType

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Constants for silenceremove filter.
#
# start_periods=1: trim one leading silence segment (ffmpeg default is 0).
# stop_periods=-1: trim ALL trailing silence segments.
# *_duration=0.05: silence must last >= 50ms to be detected (avoids
#   clipping transients that dip briefly).
# *_threshold=-40dB: amplitude floor — anything below is "silence".
#   -40dB is ~1% of full scale, conservative enough to preserve
#   quiet reverb tails while removing true dead air.
# ---------------------------------------------------------------------------
SILENCE_START_PERIODS = 1
SILENCE_STOP_PERIODS = -1
SILENCE_DURATION = 0.05
SILENCE_THRESHOLD_DB = -40

# atempo valid range — ffmpeg handles 0.5–2.0 in a single pass.
# Outside this range audio quality degrades severely.
ATEMPO_MIN = 0.5
ATEMPO_MAX = 2.0


class AudioMixer:
    """Mix transition audio: SFX overlay and/or clip audio crossfade."""

    def _calculate_offsets(
        self,
        clip_durations: list[float],
        transitions: list[TransitionEffect],
    ) -> list[float]:
        """Compute the timestamp (in seconds) where each transition starts.

        Replicates the offset accumulation from
        ``composer.py:_compose_with_transitions()`` so that SFX are placed
        at exactly the right moment.
        """
        offsets: list[float] = []
        current_duration = clip_durations[0]

        for i, trans in enumerate(transitions):
            if trans.name == TransitionType.NONE:
                offsets.append(current_duration)
                current_duration += clip_durations[i + 1]
            else:
                offset = current_duration - trans.duration
                offsets.append(offset)
                current_duration += clip_durations[i + 1] - trans.duration

        return offsets

    def _expand_sfx_paths(
        self,
        sfx_paths: list[Path],
        num_transitions: int,
    ) -> list[Path]:
        """Expand SFX list: 1 file → broadcast to all, N files → pass through.

        Raises ValueError if len(sfx_paths) != 1 and != num_transitions.
        """
        if len(sfx_paths) == 1:
            return sfx_paths * num_transitions
        if len(sfx_paths) != num_transitions:
            raise ValueError(
                f"Got {len(sfx_paths)} transition audio files, but "
                f"transition count is {num_transitions}"
            )
        return list(sfx_paths)

    def _get_audio_duration(self, path: Path) -> float:
        """Get audio duration in seconds via ffprobe."""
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
