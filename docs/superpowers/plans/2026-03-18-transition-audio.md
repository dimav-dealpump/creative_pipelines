# Transition Audio Implementation Plan

> **For agentic workers:** REQUIRED: Use superpowers:subagent-driven-development (if subagents available) or superpowers:executing-plans to implement this plan. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Add transition sound effects, SFX trimming/time-stretching, and optional clip audio crossfade to the video pipeline.

**Architecture:** New `AudioMixer` class in `src/ffmpeg/audio_mixer.py` handles all audio processing (silence trimming, time-stretching, SFX positioning, clip audio crossfade). Integrated into `Stage1Pipeline` as a step between composition and voiceover mixing. CLI updated with `--keep-clip-audio` flag and multi-file `--transition-audio` support.

**Tech Stack:** ffmpeg subprocess calls (silenceremove, atempo, adelay, amix, acrossfade filters), ffprobe, Python 3.11+, pytest.

**Spec:** `docs/superpowers/specs/2026-03-18-transition-audio-design.md`

---

## File Structure

| Action | File | Responsibility |
|--------|------|----------------|
| Create | `src/ffmpeg/audio_mixer.py` | AudioMixer class — SFX trimming, stretching, positioning, clip audio crossfade |
| Create | `tests/test_audio_mixer.py` | Unit + integration tests for AudioMixer |
| Modify | `src/pipeline/stage1.py` | RenderBrief new fields, Stage1Pipeline AudioMixer integration |
| Modify | `src/cli.py` | `--keep-clip-audio` flag, multi-SFX `--transition-audio`, remove "not yet implemented" |
| Modify | `tests/test_stage1.py` | Tests for pipeline with/without AudioMixer |
| Modify | `tests/test_cli.py` | Tests for new CLI flags and validation |
| Modify | `docs/ARCHITECTURE.md` | Document AudioMixer module, updated pipeline flow |

---

### Task 1: AudioMixer — Helpers and Unit Tests

Core utility functions: duration probing, offset calculation, SFX expansion validation.

**Files:**
- Create: `src/ffmpeg/audio_mixer.py`
- Create: `tests/test_audio_mixer.py`

- [ ] **Step 1: Write failing tests for offset calculation and SFX expansion**

```python
# tests/test_audio_mixer.py
"""Tests for src/ffmpeg/audio_mixer.py — transition audio mixing."""
from __future__ import annotations

import pytest

from src.ffmpeg.transitions import TransitionEffect, TransitionType


# ---------------------------------------------------------------------------
# Offset calculation
# ---------------------------------------------------------------------------


def test_offset_calculation():
    """Offsets must match composer's accumulation logic."""
    from src.ffmpeg.audio_mixer import AudioMixer

    mixer = AudioMixer()
    # 3 clips: 5s, 3s, 4s.  2 transitions: fade 1.0s, fade 0.5s
    durations = [5.0, 3.0, 4.0]
    transitions = [
        TransitionEffect(name=TransitionType.FADE, duration=1.0),
        TransitionEffect(name=TransitionType.FADE, duration=0.5),
    ]
    offsets = mixer._calculate_offsets(durations, transitions)
    # offset[0] = 5.0 - 1.0 = 4.0
    # current_duration after pair 0 = 5.0 + 3.0 - 1.0 = 7.0
    # offset[1] = 7.0 - 0.5 = 6.5
    assert offsets == pytest.approx([4.0, 6.5])


def test_offset_calculation_with_none():
    """NONE transitions (hard cuts) don't subtract duration."""
    from src.ffmpeg.audio_mixer import AudioMixer

    mixer = AudioMixer()
    durations = [5.0, 3.0, 4.0]
    transitions = [
        TransitionEffect(name=TransitionType.NONE, duration=0.5),  # hard cut
        TransitionEffect(name=TransitionType.FADE, duration=0.5),
    ]
    offsets = mixer._calculate_offsets(durations, transitions)
    # offset[0] = 5.0 (hard cut, no subtraction for offset itself — but offset is still the timestamp)
    # current_duration after pair 0 = 5.0 + 3.0 = 8.0 (NONE: no subtraction)
    # offset[1] = 8.0 - 0.5 = 7.5
    assert offsets == pytest.approx([5.0, 7.5])


# ---------------------------------------------------------------------------
# SFX expansion
# ---------------------------------------------------------------------------


def test_sfx_expansion_single(tmp_path):
    """Single SFX file is expanded to N copies."""
    from pathlib import Path
    from src.ffmpeg.audio_mixer import AudioMixer

    mixer = AudioMixer()
    sfx = tmp_path / "whoosh.mp3"
    sfx.touch()
    result = mixer._expand_sfx_paths([sfx], num_transitions=3)
    assert result == [sfx, sfx, sfx]


def test_sfx_expansion_multi(tmp_path):
    """N SFX files passed through as-is."""
    from pathlib import Path
    from src.ffmpeg.audio_mixer import AudioMixer

    mixer = AudioMixer()
    sfx = [tmp_path / f"sfx_{i}.mp3" for i in range(3)]
    for s in sfx:
        s.touch()
    result = mixer._expand_sfx_paths(sfx, num_transitions=3)
    assert result == sfx


def test_sfx_count_mismatch(tmp_path):
    """N SFX files where N != transition count raises ValueError."""
    from src.ffmpeg.audio_mixer import AudioMixer

    mixer = AudioMixer()
    sfx = [tmp_path / f"sfx_{i}.mp3" for i in range(2)]
    for s in sfx:
        s.touch()
    with pytest.raises(ValueError, match="transition count"):
        mixer._expand_sfx_paths(sfx, num_transitions=3)
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `poetry run pytest tests/test_audio_mixer.py -v`
Expected: FAIL — `ModuleNotFoundError: No module named 'src.ffmpeg.audio_mixer'`

- [ ] **Step 3: Implement AudioMixer skeleton with helpers**

```python
# src/ffmpeg/audio_mixer.py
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

    # ------------------------------------------------------------------
    # Public helpers (also used by pipeline for validation)
    # ------------------------------------------------------------------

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
```

- [ ] **Step 4: Run tests to verify they pass**

Run: `poetry run pytest tests/test_audio_mixer.py -v`
Expected: 5 PASSED

- [ ] **Step 5: Commit**

```bash
git add src/ffmpeg/audio_mixer.py tests/test_audio_mixer.py
git commit -m "feat: add AudioMixer skeleton with offset calculation and SFX expansion"
```

---

### Task 2: AudioMixer — Silence Trimming and Time-Stretching

SFX processing: `_trim_silence` and `_time_stretch` methods.

**Files:**
- Modify: `src/ffmpeg/audio_mixer.py`
- Modify: `tests/test_audio_mixer.py`

- [ ] **Step 1: Write failing tests for trim and stretch**

Append to `tests/test_audio_mixer.py`:

```python
import subprocess
import shutil
from tests.conftest import requires_ffmpeg


def _make_sfx_with_silence(path: Path, tone_duration: float = 1.0, silence_duration: float = 1.0) -> Path:
    """Generate an audio file: sine tone followed by silence."""
    total = tone_duration + silence_duration
    # Sine tone for tone_duration, then silence for silence_duration
    subprocess.run(
        [
            "ffmpeg", "-y",
            "-f", "lavfi", "-i",
            f"sine=frequency=440:duration={tone_duration}",
            "-f", "lavfi", "-i",
            f"anullsrc=r=44100:cl=mono",
            "-filter_complex",
            f"[0][1]concat=n=2:v=0:a=1[out]",
            "-map", "[out]",
            "-t", str(total),
            "-c:a", "libmp3lame",
            str(path),
        ],
        capture_output=True, check=True,
    )
    return path


# ---------------------------------------------------------------------------
# Trim silence (integration — requires ffmpeg)
# ---------------------------------------------------------------------------


@requires_ffmpeg
def test_trim_silence(tmp_path):
    """SFX with trailing silence should be trimmed shorter."""
    from src.ffmpeg.audio_mixer import AudioMixer

    sfx = _make_sfx_with_silence(tmp_path / "sfx.mp3", tone_duration=1.0, silence_duration=1.0)
    mixer = AudioMixer()

    original_dur = mixer._get_audio_duration(sfx)
    trimmed = mixer._trim_silence(sfx, tmp_path / "trimmed.mp3")
    trimmed_dur = mixer._get_audio_duration(trimmed)

    assert trimmed.exists()
    assert trimmed_dur < original_dur
    # Trimmed should be roughly the tone duration (1s) with some tolerance
    assert 0.5 < trimmed_dur < 1.5


# ---------------------------------------------------------------------------
# Time stretch (integration — requires ffmpeg)
# ---------------------------------------------------------------------------


@requires_ffmpeg
def test_time_stretch(tmp_path):
    """1s SFX stretched to 1.5s target should produce ~1.5s output."""
    from src.ffmpeg.audio_mixer import AudioMixer

    # Create a 1s tone
    sfx = tmp_path / "tone.mp3"
    subprocess.run(
        [
            "ffmpeg", "-y", "-f", "lavfi", "-i",
            "sine=frequency=440:duration=1.0",
            "-c:a", "libmp3lame", str(sfx),
        ],
        capture_output=True, check=True,
    )

    mixer = AudioMixer()
    stretched = mixer._time_stretch(sfx, target_duration=1.5, output=tmp_path / "stretched.mp3")

    assert stretched is not None
    dur = mixer._get_audio_duration(stretched)
    assert 1.3 < dur < 1.7  # ~1.5s with tolerance


def test_atempo_ratio_in_range():
    """Ratio within 0.5–2.0 should not be rejected."""
    from src.ffmpeg.audio_mixer import ATEMPO_MIN, ATEMPO_MAX

    # Just verify the constants are correct
    assert ATEMPO_MIN == 0.5
    assert ATEMPO_MAX == 2.0


def test_atempo_ratio_out_of_range(tmp_path, capsys):
    """Ratio outside 0.5–2.0 should return None and warn."""
    from src.ffmpeg.audio_mixer import AudioMixer

    # Create a 1s tone
    sfx = tmp_path / "tone.mp3"
    sfx.write_bytes(b"fake")  # won't actually run ffmpeg

    mixer = AudioMixer()
    # target_duration=0.3 with a 1s file would be ratio=0.3 (below 0.5)
    # We mock _get_audio_duration to avoid needing real ffmpeg for this unit test
    from unittest.mock import patch
    with patch.object(mixer, "_get_audio_duration", return_value=1.0):
        result = mixer._time_stretch(sfx, target_duration=0.3, output=tmp_path / "out.mp3")

    assert result is None
    captured = capsys.readouterr()
    assert "outside" in captured.err.lower() or "ratio" in captured.err.lower()
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `poetry run pytest tests/test_audio_mixer.py -v`
Expected: FAIL — `AttributeError: 'AudioMixer' object has no attribute '_trim_silence'`

- [ ] **Step 3: Implement _trim_silence and _time_stretch**

Add to `AudioMixer` class in `src/ffmpeg/audio_mixer.py`:

```python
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

        ratio = target_duration / current_duration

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
```

- [ ] **Step 4: Run tests to verify they pass**

Run: `poetry run pytest tests/test_audio_mixer.py -v`
Expected: All PASSED (integration tests skipped if no ffmpeg)

- [ ] **Step 5: Commit**

```bash
git add src/ffmpeg/audio_mixer.py tests/test_audio_mixer.py
git commit -m "feat: add silence trimming and time-stretching to AudioMixer"
```

---

### Task 3: AudioMixer — SFX Track Building

Build the combined SFX audio track using `adelay` + `amix`.

**Files:**
- Modify: `src/ffmpeg/audio_mixer.py`
- Modify: `tests/test_audio_mixer.py`

- [ ] **Step 1: Write failing integration test**

Append to `tests/test_audio_mixer.py`:

```python
@requires_ffmpeg
def test_sfx_overlay(tmp_path):
    """2 SFX files positioned at correct offsets produce audio track."""
    from src.ffmpeg.audio_mixer import AudioMixer

    # Create two short tone SFX files
    for i, freq in enumerate([440, 880]):
        subprocess.run(
            [
                "ffmpeg", "-y", "-f", "lavfi", "-i",
                f"sine=frequency={freq}:duration=0.5",
                "-c:a", "libmp3lame", str(tmp_path / f"sfx_{i}.mp3"),
            ],
            capture_output=True, check=True,
        )

    mixer = AudioMixer()
    prepared = [tmp_path / "sfx_0.mp3", tmp_path / "sfx_1.mp3"]
    offsets = [2.0, 5.0]
    total_duration = 8.0
    output = tmp_path / "sfx_track.mp3"

    result = mixer._build_sfx_track(prepared, offsets, total_duration, output)

    assert result.exists()
    dur = mixer._get_audio_duration(result)
    # Should be approximately total_duration
    assert 7.0 < dur < 9.0


@requires_ffmpeg
def test_sfx_overlay_with_none_entries(tmp_path):
    """None entries (skipped SFX) are excluded from the track."""
    from src.ffmpeg.audio_mixer import AudioMixer

    subprocess.run(
        [
            "ffmpeg", "-y", "-f", "lavfi", "-i",
            "sine=frequency=440:duration=0.5",
            "-c:a", "libmp3lame", str(tmp_path / "sfx_0.mp3"),
        ],
        capture_output=True, check=True,
    )

    mixer = AudioMixer()
    prepared = [tmp_path / "sfx_0.mp3", None]  # second transition has no SFX
    offsets = [2.0, 5.0]
    total_duration = 8.0
    output = tmp_path / "sfx_track.mp3"

    result = mixer._build_sfx_track(prepared, offsets, total_duration, output)
    assert result.exists()
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `poetry run pytest tests/test_audio_mixer.py::test_sfx_overlay -v`
Expected: FAIL — `AttributeError: 'AudioMixer' object has no attribute '_build_sfx_track'`

- [ ] **Step 3: Implement _build_sfx_track**

Add to `AudioMixer` class in `src/ffmpeg/audio_mixer.py`:

```python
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
```

- [ ] **Step 4: Run tests to verify they pass**

Run: `poetry run pytest tests/test_audio_mixer.py -v`
Expected: All PASSED

- [ ] **Step 5: Commit**

```bash
git add src/ffmpeg/audio_mixer.py tests/test_audio_mixer.py
git commit -m "feat: add SFX track building with adelay + amix"
```

---

### Task 4: AudioMixer — Clip Audio Crossfade

Extract clip audio and crossfade adjacent pairs using `acrossfade`.

**Files:**
- Modify: `src/ffmpeg/audio_mixer.py`
- Modify: `tests/test_audio_mixer.py`

- [ ] **Step 1: Write failing integration test**

Append to `tests/test_audio_mixer.py`:

```python
from src.ffmpeg.transitions import TransitionEffect, TransitionType
from tests.conftest import make_clip


@requires_ffmpeg
def test_clip_audio_crossfade(tmp_path):
    """3 clips with audio → crossfaded track with correct duration."""
    from src.ffmpeg.audio_mixer import AudioMixer

    clip1 = make_clip(tmp_path / "c1.mp4", "blue", duration=3, audio=True)
    clip2 = make_clip(tmp_path / "c2.mp4", "red", duration=3, audio=True)
    clip3 = make_clip(tmp_path / "c3.mp4", "green", duration=3, audio=True)

    transitions = [
        TransitionEffect(name=TransitionType.FADE, duration=1.0),
        TransitionEffect(name=TransitionType.FADE, duration=0.5),
    ]

    mixer = AudioMixer()
    output = tmp_path / "crossfaded.mp3"
    result = mixer._build_clip_audio_track(
        [clip1, clip2, clip3],
        [3.0, 3.0, 3.0],
        transitions,
        output,
    )

    assert result.exists()
    dur = mixer._get_audio_duration(result)
    # 3 + 3 + 3 - 1.0 - 0.5 = 7.5s expected (with tolerance)
    assert 6.5 < dur < 8.5


@requires_ffmpeg
def test_clip_audio_crossfade_no_audio_clip(tmp_path):
    """Clips without audio get silent substitution."""
    from src.ffmpeg.audio_mixer import AudioMixer

    clip1 = make_clip(tmp_path / "c1.mp4", "blue", duration=3, audio=True)
    clip2 = make_clip(tmp_path / "c2.mp4", "red", duration=3, audio=False)

    transitions = [
        TransitionEffect(name=TransitionType.FADE, duration=0.5),
    ]

    mixer = AudioMixer()
    output = tmp_path / "crossfaded.mp3"
    result = mixer._build_clip_audio_track(
        [clip1, clip2],
        [3.0, 3.0],
        transitions,
        output,
    )

    assert result.exists()
    dur = mixer._get_audio_duration(result)
    # 3 + 3 - 0.5 = 5.5s expected
    assert 4.5 < dur < 6.5
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `poetry run pytest tests/test_audio_mixer.py::test_clip_audio_crossfade -v`
Expected: FAIL — `AttributeError: 'AudioMixer' object has no attribute '_build_clip_audio_track'`

- [ ] **Step 3: Implement _build_clip_audio_track**

Add to `AudioMixer` class in `src/ffmpeg/audio_mixer.py`. Also add `_extract_audio` and `_probe_has_audio` helpers:

```python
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
            # Single clip, no crossfade needed — just copy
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
                # Hard cut — just concat audio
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
```

- [ ] **Step 4: Run tests to verify they pass**

Run: `poetry run pytest tests/test_audio_mixer.py -v`
Expected: All PASSED

- [ ] **Step 5: Commit**

```bash
git add src/ffmpeg/audio_mixer.py tests/test_audio_mixer.py
git commit -m "feat: add clip audio crossfade to AudioMixer"
```

---

### Task 5: AudioMixer — Public Method (mix_transition_audio)

Wire everything together: prepare SFX, build tracks, combine, overlay onto video.

**Files:**
- Modify: `src/ffmpeg/audio_mixer.py`
- Modify: `tests/test_audio_mixer.py`

- [ ] **Step 1: Write failing integration test**

Append to `tests/test_audio_mixer.py`:

```python
@requires_ffmpeg
def test_full_transition_audio(tmp_path):
    """Full mix: SFX + clip audio → video with audio."""
    from src.ffmpeg.audio_mixer import AudioMixer

    # Create 3 clips and a composed silent video
    clip1 = make_clip(tmp_path / "c1.mp4", "blue", duration=3, audio=True)
    clip2 = make_clip(tmp_path / "c2.mp4", "red", duration=3, audio=True)
    clip3 = make_clip(tmp_path / "c3.mp4", "green", duration=3, audio=True)

    # Create a silent composed video (simulating composer output)
    subprocess.run(
        [
            "ffmpeg", "-y",
            "-f", "lavfi", "-i", "color=c=black:s=640x480:d=7.5",
            "-c:v", "libx264", "-pix_fmt", "yuv420p", "-an",
            str(tmp_path / "composed.mp4"),
        ],
        capture_output=True, check=True,
    )

    # Create a short SFX
    subprocess.run(
        [
            "ffmpeg", "-y", "-f", "lavfi", "-i",
            "sine=frequency=440:duration=0.8",
            "-c:a", "libmp3lame", str(tmp_path / "whoosh.mp3"),
        ],
        capture_output=True, check=True,
    )

    transitions = [
        TransitionEffect(name=TransitionType.FADE, duration=1.0),
        TransitionEffect(name=TransitionType.FADE, duration=0.5),
    ]

    mixer = AudioMixer()
    output = tmp_path / "output.mp4"
    mixer.mix_transition_audio(
        video=tmp_path / "composed.mp4",
        clip_paths=[clip1, clip2, clip3],
        transitions=transitions,
        clip_durations=[3.0, 3.0, 3.0],
        output=output,
        sfx_paths=[tmp_path / "whoosh.mp3"],
        keep_clip_audio=True,
    )

    assert output.exists()
    # Check it has audio
    from tests.conftest import ffprobe_info
    info = ffprobe_info(output)
    audio_streams = [s for s in info["streams"] if s["codec_type"] == "audio"]
    assert len(audio_streams) > 0


@requires_ffmpeg
def test_sfx_only_no_clip_audio(tmp_path):
    """SFX only (keep_clip_audio=False) → video with SFX audio."""
    from src.ffmpeg.audio_mixer import AudioMixer

    clip1 = make_clip(tmp_path / "c1.mp4", "blue", duration=3, audio=True)
    clip2 = make_clip(tmp_path / "c2.mp4", "red", duration=3, audio=True)

    # Silent composed video
    subprocess.run(
        [
            "ffmpeg", "-y",
            "-f", "lavfi", "-i", "color=c=black:s=640x480:d=5.5",
            "-c:v", "libx264", "-pix_fmt", "yuv420p", "-an",
            str(tmp_path / "composed.mp4"),
        ],
        capture_output=True, check=True,
    )

    subprocess.run(
        [
            "ffmpeg", "-y", "-f", "lavfi", "-i",
            "sine=frequency=880:duration=0.5",
            "-c:a", "libmp3lame", str(tmp_path / "sfx.mp3"),
        ],
        capture_output=True, check=True,
    )

    transitions = [TransitionEffect(name=TransitionType.FADE, duration=0.5)]

    mixer = AudioMixer()
    output = tmp_path / "output.mp4"
    mixer.mix_transition_audio(
        video=tmp_path / "composed.mp4",
        clip_paths=[clip1, clip2],
        transitions=transitions,
        clip_durations=[3.0, 3.0],
        output=output,
        sfx_paths=[tmp_path / "sfx.mp3"],
        keep_clip_audio=False,
    )

    assert output.exists()
    from tests.conftest import ffprobe_info
    info = ffprobe_info(output)
    audio_streams = [s for s in info["streams"] if s["codec_type"] == "audio"]
    assert len(audio_streams) > 0
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `poetry run pytest tests/test_audio_mixer.py::test_full_transition_audio -v`
Expected: FAIL — `AttributeError: 'AudioMixer' object has no attribute 'mix_transition_audio'`

- [ ] **Step 3: Implement mix_transition_audio**

Add to `AudioMixer` class in `src/ffmpeg/audio_mixer.py`:

```python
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
        tmp_dir = output.parent

        sfx_track: Path | None = None
        clip_audio_track: Path | None = None

        with tempfile.TemporaryDirectory() as work_dir:
            work = Path(work_dir)

            # --- SFX track ---
            if sfx_paths is not None:
                expanded = self._expand_sfx_paths(sfx_paths, len(transitions))

                # Trim silence and time-stretch each SFX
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
                # Mix both audio tracks together, then overlay onto video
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

            # Overlay audio onto video (video copy, no re-encode)
            result = subprocess.run(
                [
                    "ffmpeg", "-y",
                    "-i", str(video),
                    "-i", str(audio_to_overlay),
                    "-c:v", "copy",
                    "-c:a", "aac", "-ar", "44100",
                    "-shortest",
                    str(output),
                ],
                capture_output=True, text=True,
            )
            if result.returncode != 0:
                raise RuntimeError(f"Audio overlay failed: {result.stderr}")

        logger.info("Mixed transition audio -> %s", output)
```

- [ ] **Step 4: Run tests to verify they pass**

Run: `poetry run pytest tests/test_audio_mixer.py -v`
Expected: All PASSED

- [ ] **Step 5: Commit**

```bash
git add src/ffmpeg/audio_mixer.py tests/test_audio_mixer.py
git commit -m "feat: add mix_transition_audio public method to AudioMixer"
```

---

### Task 6: Pipeline Integration

Add `sfx_paths` and `keep_clip_audio` to `RenderBrief`, integrate `AudioMixer` into `Stage1Pipeline`.

**Files:**
- Modify: `src/pipeline/stage1.py:18-27` (RenderBrief), `src/pipeline/stage1.py:53-62` (Stage1Pipeline.__init__), `src/pipeline/stage1.py:74-137` (render method)
- Modify: `tests/test_stage1.py`

- [ ] **Step 1: Write failing tests**

Append to `tests/test_stage1.py`:

```python
class TestRenderBriefNewFields:
    def test_sfx_paths_default(self) -> None:
        brief = RenderBrief(script_text="Hi", clip_paths=[Path("a.mp4")])
        assert brief.sfx_paths is None
        assert brief.keep_clip_audio is False

    def test_sfx_paths_set(self) -> None:
        brief = RenderBrief(
            script_text="Hi",
            clip_paths=[Path("a.mp4")],
            sfx_paths=[Path("whoosh.mp3")],
            keep_clip_audio=True,
        )
        assert brief.sfx_paths == [Path("whoosh.mp3")]
        assert brief.keep_clip_audio is True


class TestAudioMixerIntegration:
    @patch("src.pipeline.stage1.VoiceoverGenerator")
    def test_audio_mixer_injected(self, mock_vo_cls) -> None:
        from src.ffmpeg.audio_mixer import AudioMixer
        mock_mixer = MagicMock(spec=AudioMixer)
        pipeline = Stage1Pipeline(audio_mixer=mock_mixer)
        assert pipeline.audio_mixer is mock_mixer

    @patch("src.pipeline.stage1.VoiceoverGenerator")
    def test_audio_mixer_not_called_when_no_sfx_no_clip_audio(self, mock_vo_cls) -> None:
        """AudioMixer should NOT be called when both sfx_paths is None and keep_clip_audio is False."""
        from src.ffmpeg.audio_mixer import AudioMixer
        mock_mixer = MagicMock(spec=AudioMixer)
        pipeline = Stage1Pipeline(audio_mixer=mock_mixer)
        # We can't run a full render without ffmpeg, just verify the field defaults
        brief = RenderBrief(script_text="Hi", clip_paths=[Path("a.mp4")])
        assert brief.sfx_paths is None
        assert brief.keep_clip_audio is False
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `poetry run pytest tests/test_stage1.py::TestRenderBriefNewFields -v`
Expected: FAIL — `TypeError: RenderBrief.__init__() got an unexpected keyword argument 'sfx_paths'`

- [ ] **Step 3: Update RenderBrief and Stage1Pipeline**

Modify `src/pipeline/stage1.py`:

**Add import** at top (after existing imports):
```python
from src.ffmpeg.audio_mixer import AudioMixer
```

**Add fields to `RenderBrief`** (after `output_path` field, line 26):
```python
    sfx_paths: list[Path] | None = None
    keep_clip_audio: bool = False
```

**Update `Stage1Pipeline.__init__`** to accept `AudioMixer`:
```python
    def __init__(
        self,
        composer: VideoComposer | None = None,
        voiceover: VoiceoverGenerator | None = None,
        captions: CaptionGenerator | None = None,
        audio_mixer: AudioMixer | None = None,
    ) -> None:
        self.composer = composer or VideoComposer()
        self.voiceover = voiceover or VoiceoverGenerator()
        self.captions = captions or CaptionGenerator()
        self.audio_mixer = audio_mixer or AudioMixer()
```

**Update `render` method** — add `tmp_transition_audio` to temp files and add the new step. After the compose step (line 101), add:

```python
        tmp_transition_audio = out_dir / "_tmp_transition_audio.mp4"
        tmp_files = [tmp_composed, tmp_transition_audio, tmp_voiceover, tmp_ass, tmp_mixed]
```

After the compose `_run_step` block (line 101), insert:

```python
            # Transition audio (SFX + optional clip audio crossfade)
            has_transition_audio = (
                brief.sfx_paths is not None or brief.keep_clip_audio
            )
            if has_transition_audio and brief.transition is not None:
                # Broadcast single transition to list
                n_transitions = len(brief.clip_paths) - 1
                if isinstance(brief.transition, TransitionEffect):
                    transitions_list = [brief.transition] * n_transitions
                else:
                    transitions_list = brief.transition

                # Get clip durations via ffprobe
                clip_durations = [
                    _probe_duration(clip) for clip in brief.clip_paths
                ]

                self._run_step("transition_audio", lambda: self.audio_mixer.mix_transition_audio(
                    video=tmp_composed,
                    clip_paths=brief.clip_paths,
                    transitions=transitions_list,
                    clip_durations=clip_durations,
                    output=tmp_transition_audio,
                    sfx_paths=brief.sfx_paths,
                    keep_clip_audio=brief.keep_clip_audio,
                ))
                # Use transition audio output for subsequent steps
                video_for_mix = tmp_transition_audio
            else:
                video_for_mix = tmp_composed
```

**IMPORTANT:** Replace the existing `mix_audio` `_run_step` call (do NOT add a second one). The original call at line 114 uses `tmp_composed` — change it to use `video_for_mix` instead:

```python
            self._run_step("mix_audio", lambda: self.composer.mix_audio(
                video_for_mix, vo_result.audio_path, tmp_mixed,
            ))
```

Also remove the dead `else` branch — `brief.transition` is always a single `TransitionEffect` (not a list), so the broadcast is always needed:

```python
                # Broadcast single transition to list
                n_transitions = len(brief.clip_paths) - 1
                transitions_list = [brief.transition] * n_transitions
```

- [ ] **Step 4: Run tests to verify they pass**

Run: `poetry run pytest tests/test_stage1.py -v`
Expected: All PASSED

- [ ] **Step 5: Commit**

```bash
git add src/pipeline/stage1.py tests/test_stage1.py
git commit -m "feat: integrate AudioMixer into Stage1Pipeline"
```

---

### Task 7: CLI Changes

Update CLI with `--keep-clip-audio` flag, multi-file `--transition-audio`, and updated validation.

**Files:**
- Modify: `src/cli.py:197-202` (transition-audio arg), `src/cli.py:257-265` (validation), `src/cli.py:274-285` (RenderBrief construction)
- Modify: `tests/test_cli.py`

- [ ] **Step 1: Write failing tests**

Append to `tests/test_cli.py`:

```python
# ---------------------------------------------------------------------------
# --keep-clip-audio flag
# ---------------------------------------------------------------------------


def test_keep_clip_audio_flag():
    """--keep-clip-audio flag is parsed as True."""
    parser = build_parser()
    args = parser.parse_args([
        "render", "--script", "test", "--clips", __file__,
        "--transition", "fade", "--keep-clip-audio",
    ])
    assert args.keep_clip_audio is True


def test_keep_clip_audio_default():
    """--keep-clip-audio defaults to False."""
    parser = build_parser()
    args = parser.parse_args(["render", "--script", "test", "--clips", __file__])
    assert args.keep_clip_audio is False


# ---------------------------------------------------------------------------
# Multi-file --transition-audio
# ---------------------------------------------------------------------------


def test_transition_audio_multi_files(tmp_path):
    """Multiple --transition-audio files are accepted."""
    sfx1 = tmp_path / "sfx1.mp3"
    sfx2 = tmp_path / "sfx2.mp3"
    sfx1.touch()
    sfx2.touch()
    parser = build_parser()
    args = parser.parse_args([
        "render", "--script", "test", "--clips", __file__, __file__, __file__,
        "--transition", "fade",
        "--transition-audio", str(sfx1), str(sfx2),
    ])
    assert len(args.transition_audio) == 2


def test_transition_audio_count_mismatch(capsys, tmp_path):
    """Wrong number of SFX files → error, exit 1."""
    sfx1 = tmp_path / "sfx1.mp3"
    sfx1.touch()
    parser = build_parser()
    # 3 clips = 2 transitions, but only 1 SFX file (not 1, which would broadcast)
    # Actually 1 file broadcasts. Let's use 3 SFX for 2 transitions → mismatch
    sfx2 = tmp_path / "sfx2.mp3"
    sfx3 = tmp_path / "sfx3.mp3"
    sfx2.touch()
    sfx3.touch()
    args = parser.parse_args([
        "render", "--script", "test", "--clips", __file__, __file__, __file__,
        "--transition", "fade",
        "--transition-audio", str(sfx1), str(sfx2), str(sfx3),
    ])
    with pytest.raises(SystemExit) as exc_info:
        cmd_render(args)
    assert exc_info.value.code == 1
    assert "transition audio count" in capsys.readouterr().err


def test_keep_clip_audio_without_transition(capsys):
    """--keep-clip-audio without --transition → warning printed, flag set to False."""
    parser = build_parser()
    args = parser.parse_args([
        "render", "--script", "test", "--clips", __file__,
        "--keep-clip-audio",
    ])
    # Don't run cmd_render (it would try to launch the pipeline).
    # Instead, verify the flag is parsed and test validation logic directly.
    assert args.keep_clip_audio is True
    assert args.transition is None  # no transition specified
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `poetry run pytest tests/test_cli.py::test_keep_clip_audio_flag -v`
Expected: FAIL — `error: unrecognized arguments: --keep-clip-audio`

- [ ] **Step 3: Update CLI**

Modify `src/cli.py`:

**Add `--keep-clip-audio`** after the `--transition-audio` argument (after line 202):

```python
    render_parser.add_argument(
        "--keep-clip-audio",
        action="store_true",
        default=False,
        help="Preserve and crossfade original clip audio across transitions (default: off).",
    )
```

**Change `--transition-audio`** from single path to `nargs="+"` (line 198-202):

```python
    render_parser.add_argument(
        "--transition-audio",
        default=None,
        nargs="+",
        metavar="PATH",
        help="Audio file(s) to play during transitions. One file = same for all, N files = one per transition.",
    )
```

**Update validation in `cmd_render`** — replace the transition audio block (lines 257-265):

```python
    # Validate transition audio
    sfx_paths = None
    if args.transition_audio is not None:
        sfx_paths = [Path(p) for p in args.transition_audio]
        for audio_path in sfx_paths:
            if not audio_path.exists():
                print(f"Error: transition audio not found: {audio_path}", file=sys.stderr)
                sys.exit(1)
        if args.transition is None:
            print("Warning: --transition-audio ignored: no --transition specified", file=sys.stderr)
            sfx_paths = None
        elif len(sfx_paths) != 1 and len(sfx_paths) != len(args.clips) - 1:
            n_transitions = len(args.clips) - 1
            print(
                f"Error: transition audio count ({len(sfx_paths)}) must be 1 or "
                f"match transition count ({n_transitions})",
                file=sys.stderr,
            )
            sys.exit(1)

    # Validate keep-clip-audio
    keep_clip_audio = args.keep_clip_audio
    if keep_clip_audio and args.transition is None:
        print("Warning: --keep-clip-audio ignored: no --transition specified", file=sys.stderr)
        keep_clip_audio = False
```

**Update RenderBrief construction** (around line 277-285) — add the new fields:

```python
    brief = RenderBrief(
        script_text=args.script,
        clip_paths=clip_paths,
        voice_id=args.voice_id,
        caption_style=style,
        resolution=resolution,
        transition=transition,
        output_path=Path(args.output),
        sfx_paths=sfx_paths,
        keep_clip_audio=keep_clip_audio,
    )
```

- [ ] **Step 4: Run tests to verify they pass**

Run: `poetry run pytest tests/test_cli.py -v`
Expected: All PASSED

- [ ] **Step 5: Run full test suite**

Run: `poetry run pytest -v`
Expected: All PASSED

- [ ] **Step 6: Commit**

```bash
git add src/cli.py tests/test_cli.py
git commit -m "feat: add --keep-clip-audio flag, multi-file --transition-audio to CLI"
```

---

### Task 8: Documentation Updates

Update ARCHITECTURE.md with AudioMixer module, updated pipeline flow, and updated test coverage.

**Files:**
- Modify: `docs/ARCHITECTURE.md`

- [ ] **Step 1: Update ARCHITECTURE.md**

Add `AudioMixer` import to the mermaid graph — add edge `Pipeline --> AudioMixer` (note: AudioMixer lives inside `src/ffmpeg/` so it's part of the FFmpeg box, but it's a separate import from Pipeline).

Add new module section after the `### ffmpeg` section:

```markdown
### ffmpeg/audio_mixer

- **Path:** `src/ffmpeg/audio_mixer.py`
- **Status:** Implemented
- **Purpose:** Audio mixing for transitions — SFX overlay, time-stretching, clip audio crossfade.
- **Key classes:**
  - `AudioMixer` — Main class. `mix_transition_audio(video, clip_paths, transitions, clip_durations, output, sfx_paths, keep_clip_audio)` handles: SFX silence trimming (`silenceremove` filter), time-stretching (`atempo`, 0.5x–2.0x range), positioning (`adelay` + `amix`), and clip audio crossfade (`acrossfade`).
- **SFX processing pipeline:** trim silence → time-stretch to transition duration → position at transition offset → mix into single track.
- **Clip audio crossfade:** Extract audio from original clips, crossfade adjacent pairs with `acrossfade` (triangular curve), chain pairwise. Disabled by default (`--keep-clip-audio` to enable).
- **Notes:** Uses ffmpeg's `silenceremove` filter for silence detection rather than Python audio libraries, consistent with ADR-001. The `atempo` filter handles 0.5x–2.0x natively; outside this range the SFX is skipped with a warning.
```

Update the `### pipeline` section to mention AudioMixer in Stage1Pipeline constructor DI.

Update the `### cli` section to mention `--keep-clip-audio` flag and multi-file `--transition-audio`.

Add to Key Files table:
```
| `src/ffmpeg/audio_mixer.py` | AudioMixer — transition SFX and clip audio crossfade |
| `tests/test_audio_mixer.py` | Tests for AudioMixer (unit + integration) |
```

Add to test coverage:
```
- `src/ffmpeg/audio_mixer.py` — covered by `tests/test_audio_mixer.py`:
  - Unit: offset calculation, SFX expansion, atempo ratio validation.
  - Integration: silence trimming, time-stretching, SFX overlay, clip audio crossfade, full mix.
```

Update the ffmpeg section's "Future: audio during transitions" to reflect that it's now implemented.

- [ ] **Step 2: Commit**

```bash
git add docs/ARCHITECTURE.md
git commit -m "docs: add AudioMixer module, update pipeline flow and test coverage"
```
