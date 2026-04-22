from __future__ import annotations

import json
import logging
import shutil
import subprocess
import tempfile
import time
from pathlib import Path

from src.ffmpeg.transitions import TransitionEffect, TransitionType

logger = logging.getLogger(__name__)


class VideoComposer:
    def compose(
        self,
        clips: list[Path],
        output: Path,
        resolution: tuple[int, int] = (1080, 1920),
        transitions: list[TransitionEffect] | TransitionEffect | None = None,
    ) -> Path:
        """Merge clips into a single video at the target resolution.

        Resolution is (width, height) — default is 1080x1920 (portrait/vertical).
        Creates output parent directories if they don't exist.
        Overwrites output file if it already exists.
        Returns the output path.
        """
        start = time.monotonic()
        self._check_ffmpeg()
        self._validate_clips(clips)
        output.parent.mkdir(parents=True, exist_ok=True)

        # Normalize transitions list
        use_transitions = transitions is not None and len(clips) > 1
        if use_transitions:
            if isinstance(transitions, TransitionEffect):
                transitions = [transitions] * (len(clips) - 1)
            if len(transitions) != len(clips) - 1:
                raise ValueError(
                    f"Expected {len(clips) - 1} transitions, got {len(transitions)}"
                )

        with tempfile.TemporaryDirectory() as tmp_dir:
            tmp = Path(tmp_dir)
            normalized = []
            total = len(clips)
            for i, clip in enumerate(clips):
                norm_path = self._normalize_clip(clip, tmp, i, total, resolution)
                normalized.append(norm_path)

            if use_transitions:
                self._compose_with_transitions(normalized, transitions, output)
            else:
                self._concat(normalized, output)

        elapsed = time.monotonic() - start
        logger.info("Composed %d clips in %.1fs -> %s", len(clips), elapsed, output)
        return output

    def _check_ffmpeg(self) -> None:
        if shutil.which("ffmpeg") is None:
            raise RuntimeError(
                "ffmpeg not found. Install it with: brew install ffmpeg"
            )

    def _validate_clips(self, clips: list[Path]) -> None:
        if not clips:
            raise ValueError("No clips provided")
        for clip in clips:
            if not clip.exists():
                raise FileNotFoundError(f"Clip not found: {clip}")

    def _probe_duration(self, clip: Path) -> float:
        """Get clip duration in seconds via ffprobe."""
        result = subprocess.run(
            [
                "ffprobe", "-v", "quiet",
                "-print_format", "json",
                "-show_format", str(clip),
            ],
            capture_output=True,
            text=True,
        )
        if result.returncode != 0:
            raise RuntimeError(f"ffprobe failed for {clip}: {result.stderr}")
        data = json.loads(result.stdout)
        return float(data["format"]["duration"])

    def _probe_has_audio(self, clip: Path) -> bool:
        result = subprocess.run(
            [
                "ffprobe", "-v", "quiet",
                "-print_format", "json",
                "-show_streams", str(clip),
            ],
            capture_output=True,
            text=True,
        )
        if result.returncode != 0:
            raise RuntimeError(f"ffprobe failed for {clip}: {result.stderr}")
        data = json.loads(result.stdout)
        return any(s.get("codec_type") == "audio" for s in data.get("streams", []))

    def _normalize_clip(
        self, clip: Path, target_dir: Path, index: int, total: int,
        resolution: tuple[int, int],
    ) -> Path:
        start = time.monotonic()
        w, h = resolution
        out_path = target_dir / f"clip_{index:03d}.mp4"

        has_audio = self._probe_has_audio(clip)

        cmd = ["ffmpeg", "-y", "-i", str(clip)]

        if not has_audio:
            cmd += ["-f", "lavfi", "-i", "anullsrc=r=44100:cl=stereo"]

        vf = (
            f"fps=30,"
            f"scale={w}:{h}:force_original_aspect_ratio=decrease,"
            f"pad={w}:{h}:(ow-iw)/2:(oh-ih)/2"
        )
        cmd += ["-vf", vf]

        cmd += ["-c:v", "libx264", "-preset", "medium", "-crf", "23", "-pix_fmt", "yuv420p"]

        cmd += ["-c:a", "aac", "-ar", "44100", "-ac", "2"]

        if not has_audio:
            cmd += ["-shortest"]

        cmd.append(str(out_path))

        logger.info("Normalizing clip %d/%d: %s", index + 1, total, clip)
        src_dur = self._probe_duration(clip)
        result = subprocess.run(cmd, capture_output=True, text=True)
        if result.returncode != 0:
            raise RuntimeError(f"ffmpeg normalization failed for {clip}: {result.stderr}")

        # Warn if normalization lost significant duration (re-encode can shave frames)
        out_dur = self._probe_duration(out_path)
        dur_loss = src_dur - out_dur
        if dur_loss > 0.1:
            logger.warning(
                "Clip %d/%d lost %.2fs during normalization (%.2fs -> %.2fs): %s",
                index + 1, total, dur_loss, src_dur, out_dur, clip,
            )

        elapsed = time.monotonic() - start
        logger.info("Normalized clip %d/%d in %.1fs", index + 1, total, elapsed)
        return out_path

    def _concat(self, normalized_clips: list[Path], output: Path) -> None:
        concat_file = normalized_clips[0].parent / "concat.txt"
        with open(concat_file, "w") as f:
            for clip in normalized_clips:
                safe = str(clip).replace("'", "'\\''")
                f.write(f"file '{safe}'\n")

        logger.info("Concatenating %d clips -> %s", len(normalized_clips), output)
        start = time.monotonic()
        result = subprocess.run(
            [
                "ffmpeg", "-y",
                "-f", "concat", "-safe", "0",
                "-i", str(concat_file),
                "-c", "copy",
                str(output),
            ],
            capture_output=True,
            text=True,
        )
        if result.returncode != 0:
            raise RuntimeError(f"ffmpeg concat failed: {result.stderr}")

        elapsed = time.monotonic() - start
        logger.info("Concatenated in %.1fs", elapsed)

    def _compose_with_transitions(
        self,
        normalized_clips: list[Path],
        transitions: list[TransitionEffect],
        output: Path,
    ) -> None:
        """Compose clips with xfade transitions via filter_complex."""
        durations = [self._probe_duration(c) for c in normalized_clips]

        # xfade requires the transition to fit inside both adjacent clips.
        # Cut-rhythm mode can trim clips below the configured transition
        # duration, so rather than fail the whole render, demote such
        # transitions to a hard cut and log a warning.
        transitions = list(transitions)
        for i, trans in enumerate(transitions):
            if trans.name == TransitionType.NONE:
                continue
            min_adj = min(durations[i], durations[i + 1])
            if trans.duration >= min_adj:
                logger.warning(
                    "Transition %d (%s, %.2fs) >= shortest adjacent clip "
                    "(%.2fs); downgrading to hard cut",
                    i, trans.name.value, trans.duration, min_adj,
                )
                transitions[i] = TransitionEffect(
                    name=TransitionType.NONE, duration=trans.duration,
                )

        # Build filter_complex
        n = len(normalized_clips)
        filter_parts = []

        # Set consistent timebase on each input
        for i in range(n):
            filter_parts.append(f"[{i}:v]settb=AVTB[v{i}]")

        # Chain xfade / concat filters
        prev_label = "v0"
        current_duration = durations[0]

        for i, trans in enumerate(transitions):
            next_label = f"v{i + 1}"
            is_last = i == len(transitions) - 1
            out_label = "vout" if is_last else f"vx{i}"

            if trans.name == TransitionType.NONE:
                filter_parts.append(
                    f"[{prev_label}][{next_label}]concat=n=2:v=1:a=0[{out_label}]"
                )
                current_duration += durations[i + 1]
                logger.info("Hard cut between clip %d and %d", i, i + 1)
            else:
                offset = current_duration - trans.duration
                filter_parts.append(
                    f"[{prev_label}][{next_label}]xfade=transition={trans.name.value}:"
                    f"duration={trans.duration}:offset={offset:.3f}[{out_label}]"
                )
                current_duration += durations[i + 1] - trans.duration
                logger.info(
                    "Applying %s (%.1fs) between clip %d and %d",
                    trans.name.value, trans.duration, i, i + 1,
                )

            prev_label = out_label

        filter_str = ";".join(filter_parts)

        # Build ffmpeg command
        cmd = ["ffmpeg", "-y"]
        for clip in normalized_clips:
            cmd += ["-i", str(clip)]
        cmd += [
            "-filter_complex", filter_str,
            "-map", f"[{prev_label}]",
            "-c:v", "libx264", "-preset", "medium", "-crf", "23",
            "-pix_fmt", "yuv420p",
            "-an",
            str(output),
        ]

        logger.info("Running xfade composition: %s", " ".join(cmd))
        result = subprocess.run(cmd, capture_output=True, text=True)
        if result.returncode != 0:
            raise RuntimeError(f"ffmpeg xfade failed: {result.stderr}")

    def mix_audio(self, video: Path, audio: Path, output: Path) -> Path:
        """Overlay audio onto video, replacing any existing audio.

        When audio is longer than video (e.g. voiceover extends past the last
        clip), the last video frame is held via ``tpad`` so the full voiceover
        plays instead of being truncated.
        """
        self._check_ffmpeg()
        output.parent.mkdir(parents=True, exist_ok=True)

        video_dur = self._probe_duration(video)
        audio_dur = self._probe_duration(audio)

        if audio_dur > video_dur:
            # Pad video with last frame so it matches audio length.
            # Add 0.5s buffer — ffprobe durations can be slightly off (VBR, container overhead)
            pad_dur = audio_dur - video_dur + 0.5
            logger.info(
                "Audio (%.1fs) longer than video (%.1fs) — padding video by %.1fs",
                audio_dur, video_dur, pad_dur,
            )
            cmd = [
                "ffmpeg", "-y",
                "-i", str(video),
                "-i", str(audio),
                "-filter_complex",
                f"[0:v]tpad=stop_mode=clone:stop_duration={pad_dur:.3f}[vpad]",
                "-map", "[vpad]",
                "-map", "1:a",
                "-c:v", "libx264", "-preset", "medium", "-crf", "23",
                "-pix_fmt", "yuv420p",
                "-c:a", "aac", "-ar", "44100",
                str(output),
            ]
        else:
            # Audio is shorter than or roughly equal to video — just map both
            # streams without -shortest.  -shortest would truncate the OUTPUT
            # to whichever stream is shorter, which can cut video frames due
            # to ffprobe duration imprecision (VBR, container overhead).
            # A slightly longer video with silence at the end is harmless;
            # truncating video causes a frozen-frame bug downstream.
            logger.info(
                "Audio (%.2fs) <= video (%.2fs) — mapping both streams without truncation",
                audio_dur, video_dur,
            )
            cmd = [
                "ffmpeg", "-y",
                "-i", str(video),
                "-i", str(audio),
                "-map", "0:v",
                "-map", "1:a",
                "-c:v", "copy",
                "-c:a", "aac", "-ar", "44100",
                str(output),
            ]

        result = subprocess.run(cmd, capture_output=True, text=True)
        if result.returncode != 0:
            raise RuntimeError(f"Audio mix failed: {result.stderr}")
        logger.info("Mixed audio -> %s", output)
        return output

    def burn_subtitles(self, video: Path, ass_file: Path, output: Path) -> Path:
        """Burn ASS subtitles into video. Requires ffmpeg with libass."""
        self._check_ffmpeg()
        output.parent.mkdir(parents=True, exist_ok=True)
        result = subprocess.run(
            [
                "ffmpeg", "-y",
                "-i", str(video),
                "-vf", f"ass={ass_file}",
                "-c:v", "libx264", "-preset", "medium", "-crf", "23",
                "-c:a", "copy",
                str(output),
            ],
            capture_output=True, text=True,
        )
        if result.returncode != 0:
            raise RuntimeError(f"Subtitle burn failed: {result.stderr}")
        logger.info("Burned subtitles -> %s", output)
        return output
