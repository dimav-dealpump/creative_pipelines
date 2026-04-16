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

    def _trim_silence(self, sfx_path: Path, output: Path) -> Path:
        """Remove leading and trailing silence from an audio file.

        Uses ffmpeg's ``silenceremove`` filter.  See module-level constants
        for threshold/duration rationale.
        """
        af = (
            f"silenceremove="
            f"start_periods={SILENCE_START_PERIODS}:"
            f"start_duration={SILENCE_DURATION}:"
            f"start_threshold={SILENCE_THRESHOLD_DB}dB:"
            f"stop_periods={SILENCE_STOP_PERIODS}:"
            f"stop_duration={SILENCE_DURATION}:"
            f"stop_threshold={SILENCE_THRESHOLD_DB}dB"
        )
        result = subprocess.run(
            ["ffmpeg", "-y", "-i", str(sfx_path), "-af", af, str(output)],
            capture_output=True, text=True,
        )
        if result.returncode != 0:
            raise RuntimeError(f"silenceremove failed for {sfx_path}: {result.stderr}")
        logger.info("Trimmed silence: %s -> %s", sfx_path, output)
        return output

    def _time_stretch(
        self,
        audio_path: Path,
        target_duration: float,
        output: Path,
    ) -> Path | None:
        """Stretch or compress audio to match *target_duration*.

        Uses ffmpeg ``atempo`` filter (valid range 0.5x–2.0x).
        Returns None and prints a warning if the required ratio is
        outside the valid range.
        """
        current_duration = self._get_audio_duration(audio_path)
        if current_duration <= 0:
            return None

        ratio = current_duration / target_duration

        if not (ATEMPO_MIN <= ratio <= ATEMPO_MAX):
            print(
                f"Warning: atempo ratio {ratio:.2f} outside valid range "
                f"({ATEMPO_MIN}–{ATEMPO_MAX}), skipping SFX for this transition",
                file=sys.stderr,
            )
            return None

        result = subprocess.run(
            [
                "ffmpeg", "-y",
                "-i", str(audio_path),
                "-af", f"atempo={ratio:.4f}",
                str(output),
            ],
            capture_output=True, text=True,
        )
        if result.returncode != 0:
            raise RuntimeError(f"atempo failed for {audio_path}: {result.stderr}")
        logger.info("Time-stretched %s (ratio=%.2f) -> %s", audio_path, ratio, output)
        return output

    def _build_sfx_track(
        self,
        prepared_sfx: list[Path | None],
        offsets: list[float],
        total_duration: float,
        output: Path,
    ) -> Path:
        """Position each SFX at its transition offset, mix into one track.

        Uses ``adelay`` to position each SFX and ``amix`` to combine.
        A silent ``anullsrc`` base track ensures the output spans
        *total_duration*.  The ``-t`` flag is placed before the anullsrc
        input so it only limits the base track, not the SFX inputs.
        """
        # Filter out None entries (skipped due to atempo ratio)
        active: list[tuple[Path, float]] = [
            (path, offset)
            for path, offset in zip(prepared_sfx, offsets)
            if path is not None
        ]

        if not active:
            # All SFX skipped — produce a silent track
            result = subprocess.run(
                [
                    "ffmpeg", "-y",
                    "-f", "lavfi", "-t", f"{total_duration:.3f}",
                    "-i", "anullsrc=r=44100:cl=stereo",
                    "-c:a", "libmp3lame",
                    str(output),
                ],
                capture_output=True, text=True,
            )
            if result.returncode != 0:
                raise RuntimeError(f"Failed to create silent track: {result.stderr}")
            return output

        # Build command: anullsrc base + each SFX input
        cmd = [
            "ffmpeg", "-y",
            "-f", "lavfi", "-t", f"{total_duration:.3f}",
            "-i", "anullsrc=r=44100:cl=stereo",
        ]
        for path, _ in active:
            cmd += ["-i", str(path)]

        # Build filter_complex: adelay each SFX, then amix all
        filter_parts = []
        for idx, (_, offset) in enumerate(active):
            delay_ms = int(offset * 1000)
            input_idx = idx + 1  # 0 is anullsrc
            filter_parts.append(f"[{input_idx}]adelay={delay_ms}|{delay_ms}[s{idx}]")

        mix_inputs = "[0]" + "".join(f"[s{i}]" for i in range(len(active)))
        filter_parts.append(f"{mix_inputs}amix=inputs={len(active) + 1}:duration=first")

        cmd += ["-filter_complex", ";".join(filter_parts)]
        cmd += ["-c:a", "libmp3lame", str(output)]

        result = subprocess.run(cmd, capture_output=True, text=True)
        if result.returncode != 0:
            raise RuntimeError(f"SFX track build failed: {result.stderr}")
        logger.info("Built SFX track with %d effects -> %s", len(active), output)
        return output

    def _probe_has_audio(self, clip: Path) -> bool:
        """Check if a media file has an audio stream."""
        result = subprocess.run(
            [
                "ffprobe", "-v", "quiet",
                "-print_format", "json",
                "-show_streams", str(clip),
            ],
            capture_output=True, text=True,
        )
        if result.returncode != 0:
            raise RuntimeError(f"ffprobe failed for {clip}: {result.stderr}")
        data = json.loads(result.stdout)
        return any(s.get("codec_type") == "audio" for s in data.get("streams", []))

    def _extract_audio(self, clip: Path, duration: float, output: Path) -> Path:
        """Extract audio from a video clip, or create silent audio if none exists."""
        if self._probe_has_audio(clip):
            result = subprocess.run(
                [
                    "ffmpeg", "-y", "-i", str(clip),
                    "-vn", "-c:a", "libmp3lame", "-ar", "44100", "-ac", "2",
                    str(output),
                ],
                capture_output=True, text=True,
            )
        else:
            result = subprocess.run(
                [
                    "ffmpeg", "-y",
                    "-f", "lavfi", "-t", f"{duration:.3f}",
                    "-i", "anullsrc=r=44100:cl=stereo",
                    "-c:a", "libmp3lame",
                    str(output),
                ],
                capture_output=True, text=True,
            )
        if result.returncode != 0:
            raise RuntimeError(f"Audio extraction failed for {clip}: {result.stderr}")
        return output

    def _build_clip_audio_track(
        self,
        clip_paths: list[Path],
        clip_durations: list[float],
        transitions: list[TransitionEffect],
        output: Path,
    ) -> Path:
        """Extract audio from clips and crossfade adjacent pairs.

        Uses ``acrossfade`` with triangular curve, chained pairwise
        (same pattern as xfade in composer.py).  Clips without audio
        get a silent track substituted.
        """
        tmp_dir = output.parent

        # Extract audio from each clip
        audio_files: list[Path] = []
        for i, (clip, dur) in enumerate(zip(clip_paths, clip_durations)):
            audio_out = tmp_dir / f"_tmp_clip_audio_{i}.mp3"
            self._extract_audio(clip, dur, audio_out)
            audio_files.append(audio_out)

        if len(audio_files) == 1:
            audio_files[0].rename(output)
            return output

        # Chain acrossfade pairwise via filter_complex
        n = len(audio_files)
        cmd = ["ffmpeg", "-y"]
        for af in audio_files:
            cmd += ["-i", str(af)]

        filter_parts = []
        prev_label = "0:a"

        for i, trans in enumerate(transitions):
            next_label = f"{i + 1}:a"
            is_last = i == len(transitions) - 1
            out_label = "aout" if is_last else f"ax{i}"

            duration = trans.duration if trans.name != TransitionType.NONE else 0.0

            if duration > 0:
                filter_parts.append(
                    f"[{prev_label}][{next_label}]acrossfade=d={duration:.3f}:"
                    f"c1=tri:c2=tri[{out_label}]"
                )
            else:
                filter_parts.append(
                    f"[{prev_label}][{next_label}]concat=n=2:v=0:a=1[{out_label}]"
                )

            prev_label = out_label

        cmd += ["-filter_complex", ";".join(filter_parts)]
        cmd += ["-map", f"[{prev_label}]", "-c:a", "libmp3lame", str(output)]

        result = subprocess.run(cmd, capture_output=True, text=True)
        if result.returncode != 0:
            raise RuntimeError(f"Clip audio crossfade failed: {result.stderr}")
        logger.info("Built clip audio crossfade track -> %s", output)

        # Clean up extracted audio files
        for af in audio_files:
            if af.exists():
                af.unlink()

        return output

    def mix_transition_audio(
        self,
        video: Path,
        clip_paths: list[Path],
        transitions: list[TransitionEffect],
        clip_durations: list[float],
        output: Path,
        sfx_paths: list[Path] | None = None,
        keep_clip_audio: bool = False,
    ) -> None:
        """Add transition audio to a composed video.

        Produces a new video file with:
        - SFX positioned at transition timestamps (if *sfx_paths* provided)
        - Crossfaded clip audio (if *keep_clip_audio* is True)
        - Both mixed together when both are enabled

        The pipeline's ``mix_audio()`` later overlays TTS voiceover on top.
        """
        import tempfile

        total_duration = self._get_audio_duration(video)
        offsets = self._calculate_offsets(clip_durations, transitions)

        sfx_track: Path | None = None
        clip_audio_track: Path | None = None

        with tempfile.TemporaryDirectory() as work_dir:
            work = Path(work_dir)

            # --- SFX track ---
            if sfx_paths is not None:
                expanded = self._expand_sfx_paths(sfx_paths, len(transitions))

                prepared: list[Path | None] = []
                for i, (sfx, trans) in enumerate(zip(expanded, transitions)):
                    if trans.name == TransitionType.NONE:
                        prepared.append(None)
                        continue
                    trimmed = self._trim_silence(sfx, work / f"trimmed_{i}.mp3")
                    stretched = self._time_stretch(
                        trimmed, trans.duration, work / f"stretched_{i}.mp3",
                    )
                    prepared.append(stretched)

                sfx_track = work / "sfx_track.mp3"
                self._build_sfx_track(prepared, offsets, total_duration, sfx_track)

            # --- Clip audio crossfade track ---
            if keep_clip_audio:
                clip_audio_track = work / "clip_audio.mp3"
                self._build_clip_audio_track(
                    clip_paths, clip_durations, transitions, clip_audio_track,
                )

            # --- Combine tracks and overlay onto video ---
            if sfx_track is not None and clip_audio_track is not None:
                combined = work / "combined_audio.mp3"
                result = subprocess.run(
                    [
                        "ffmpeg", "-y",
                        "-i", str(sfx_track),
                        "-i", str(clip_audio_track),
                        "-filter_complex", "[0][1]amix=inputs=2[aout]",
                        "-map", "[aout]",
                        "-c:a", "libmp3lame",
                        str(combined),
                    ],
                    capture_output=True, text=True,
                )
                if result.returncode != 0:
                    raise RuntimeError(f"Audio combine failed: {result.stderr}")
                audio_to_overlay = combined
            elif sfx_track is not None:
                audio_to_overlay = sfx_track
            else:
                audio_to_overlay = clip_audio_track

            # Overlay audio onto video (video copy, no re-encode).
            # NOTE: Do NOT use -shortest here. The transition audio track
            # may be slightly shorter than the video due to floating-point
            # rounding in amix/adelay filters.  -shortest would silently
            # truncate the video, causing the downstream voiceover mix to
            # see a shorter video and trigger tpad (frozen last frame).
            # Instead, map both streams explicitly — any small audio/video
            # length mismatch is harmless (audio pads with silence, video
            # plays to its natural end).
            result = subprocess.run(
                [
                    "ffmpeg", "-y",
                    "-i", str(video),
                    "-i", str(audio_to_overlay),
                    "-map", "0:v",
                    "-map", "1:a",
                    "-c:v", "copy",
                    "-c:a", "aac", "-ar", "44100",
                    str(output),
                ],
                capture_output=True, text=True,
            )
            if result.returncode != 0:
                raise RuntimeError(f"Audio overlay failed: {result.stderr}")

        logger.info("Mixed transition audio -> %s", output)
