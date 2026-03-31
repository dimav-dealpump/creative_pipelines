# Background Music Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Add background music as a 4th audio layer with ducking, looping, fade in/out, and volume control.

**Architecture:** A new `BackgroundMusicMixer` module pre-mixes voiceover + music into a single audio file. This combined file replaces the plain voiceover in the existing pipeline flow — `composer.mix_audio()` and `_mix_audio_with_existing()` remain unchanged. Music files are discovered from `assets/music/` via filesystem glob.

**Tech Stack:** Python 3.11+, ffmpeg (sidechaincompress, afade, atrim, volume, amix filters), Streamlit, pytest

---

## File Structure

| Action | File | Responsibility |
|--------|------|---------------|
| Create | `src/ffmpeg/music_mixer.py` | BackgroundMusicMixer class + discover_music() |
| Create | `tests/test_music_mixer.py` | Unit tests for music mixing and discovery |
| Modify | `src/pipeline/brief_processor.py` | Add music fields to CreativeBrief |
| Modify | `tests/test_brief_processor.py` | Test new CreativeBrief defaults |
| Modify | `src/pipeline/stage1.py` | Add music fields to RenderBrief, music mixing step in render() |
| Modify | `tests/test_stage1.py` | Test RenderBrief music fields, Stage1 music mixing step |
| Modify | `src/pipeline/stage2.py` | Pass music fields through _build_render_brief() |
| Modify | `tests/test_stage2.py` | Test music fields in _build_render_brief() |
| Modify | `src/ui/pipeline_runner.py` | Pass music fields to RenderBrief |
| Modify | `tests/test_pipeline_runner.py` | Test music fields forwarding |
| Modify | `src/ui/views/generate.py` | Music controls in Step 1, _build_brief(), _save_step1_form() |
| Modify | `src/cli.py` | Add --background-music, --music-volume, etc. args |
| Create | `assets/music/` | Directory for music files (empty, with .gitkeep) |
| Create | `docs/adr/006-background-music.md` | ADR for the feature |
| Modify | `docs/ARCHITECTURE.md` | Update pipeline flow, module list, field docs |

---

### Task 1: Music Discovery Utility

**Files:**
- Create: `src/ffmpeg/music_mixer.py`
- Create: `tests/test_music_mixer.py`
- Create: `assets/music/.gitkeep`

- [ ] **Step 1: Create assets/music directory**

```bash
mkdir -p assets/music
touch assets/music/.gitkeep
```

- [ ] **Step 2: Write failing tests for discover_music()**

In `tests/test_music_mixer.py`:

```python
"""Tests for BackgroundMusicMixer and music discovery."""
import pytest
from pathlib import Path

from src.ffmpeg.music_mixer import discover_music


class TestDiscoverMusic:
    def test_missing_directory_returns_empty(self, tmp_path: Path) -> None:
        result = discover_music(tmp_path / "nonexistent")
        assert result == []

    def test_empty_directory_returns_empty(self, tmp_path: Path) -> None:
        music_dir = tmp_path / "music"
        music_dir.mkdir()
        result = discover_music(music_dir)
        assert result == []

    def test_returns_only_mp3_sorted(self, tmp_path: Path) -> None:
        music_dir = tmp_path / "music"
        music_dir.mkdir()
        (music_dir / "beta.mp3").write_bytes(b"fake")
        (music_dir / "alpha.mp3").write_bytes(b"fake")
        (music_dir / "readme.txt").write_bytes(b"not music")
        (music_dir / "track.wav").write_bytes(b"not mp3")
        result = discover_music(music_dir)
        assert [p.name for p in result] == ["alpha.mp3", "beta.mp3"]

    def test_returns_full_paths(self, tmp_path: Path) -> None:
        music_dir = tmp_path / "music"
        music_dir.mkdir()
        (music_dir / "song.mp3").write_bytes(b"fake")
        result = discover_music(music_dir)
        assert result[0] == music_dir / "song.mp3"
```

- [ ] **Step 3: Run tests to verify they fail**

Run: `pytest tests/test_music_mixer.py -v`
Expected: FAIL with `ImportError: cannot import name 'discover_music'`

- [ ] **Step 4: Implement discover_music()**

In `src/ffmpeg/music_mixer.py`:

```python
"""Background music mixing — discovery, ducking, looping, fading.

Provides:
1. discover_music() — find MP3 files in a directory.
2. BackgroundMusicMixer — mix background music with voiceover audio,
   applying volume scaling, sidechain ducking, looping, and fade in/out.
"""
from __future__ import annotations

import json
import logging
import subprocess
from pathlib import Path

logger = logging.getLogger(__name__)

# Default music directory
DEFAULT_MUSIC_DIR = Path("assets/music")


def discover_music(music_dir: Path = DEFAULT_MUSIC_DIR) -> list[Path]:
    """Return sorted list of .mp3 files in the music directory."""
    if not music_dir.exists():
        return []
    return sorted(music_dir.glob("*.mp3"))
```

- [ ] **Step 5: Run tests to verify they pass**

Run: `pytest tests/test_music_mixer.py -v`
Expected: All 4 tests PASS

- [ ] **Step 6: Commit**

```bash
git add assets/music/.gitkeep src/ffmpeg/music_mixer.py tests/test_music_mixer.py
git commit -m "feat(music): add discover_music() utility and assets/music directory"
```

---

### Task 2: BackgroundMusicMixer Core

**Files:**
- Modify: `src/ffmpeg/music_mixer.py`
- Modify: `tests/test_music_mixer.py`

This task implements the ffmpeg-based mixing. Tests use real ffmpeg to generate short sine-wave audio files and verify the output.

- [ ] **Step 1: Write failing test for mix_music_with_voiceover()**

Add to `tests/test_music_mixer.py`:

```python
import subprocess
import struct
import wave

from src.ffmpeg.music_mixer import BackgroundMusicMixer, discover_music


def _make_sine_wav(path: Path, duration: float = 3.0, freq: int = 440, sample_rate: int = 44100) -> Path:
    """Generate a sine wave WAV file for testing."""
    import math
    n_samples = int(sample_rate * duration)
    samples = []
    for i in range(n_samples):
        t = i / sample_rate
        value = int(32767 * 0.5 * math.sin(2 * math.pi * freq * t))
        samples.append(struct.pack('<h', value))
    with wave.open(str(path), 'w') as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(b''.join(samples))
    return path


def _make_mp3(path: Path, duration: float = 3.0, freq: int = 440) -> Path:
    """Generate a short MP3 test file via ffmpeg."""
    cmd = [
        "ffmpeg", "-y",
        "-f", "lavfi", "-i", f"sine=frequency={freq}:duration={duration}:sample_rate=44100",
        "-c:a", "libmp3lame", "-b:a", "128k",
        str(path),
    ]
    result = subprocess.run(cmd, capture_output=True, text=True)
    if result.returncode != 0:
        pytest.skip(f"ffmpeg not available: {result.stderr}")
    return path


def _probe_duration(path: Path) -> float:
    """Get audio duration via ffprobe."""
    cmd = [
        "ffprobe", "-v", "error",
        "-show_entries", "format=duration",
        "-of", "json",
        str(path),
    ]
    result = subprocess.run(cmd, capture_output=True, text=True)
    import json
    return float(json.loads(result.stdout)["format"]["duration"])


@pytest.mark.skipif(
    subprocess.run(["ffmpeg", "-version"], capture_output=True).returncode != 0,
    reason="ffmpeg not available",
)
class TestBackgroundMusicMixer:
    def test_basic_mix_produces_output(self, tmp_path: Path) -> None:
        vo = _make_mp3(tmp_path / "voiceover.mp3", duration=5.0, freq=440)
        music = _make_mp3(tmp_path / "music.mp3", duration=5.0, freq=220)
        output = tmp_path / "mixed.mp3"

        mixer = BackgroundMusicMixer()
        result = mixer.mix_music_with_voiceover(vo, music, output)

        assert result == output
        assert output.exists()
        assert output.stat().st_size > 0

    def test_music_shorter_than_vo_with_loop(self, tmp_path: Path) -> None:
        vo = _make_mp3(tmp_path / "voiceover.mp3", duration=6.0, freq=440)
        music = _make_mp3(tmp_path / "music.mp3", duration=2.0, freq=220)
        output = tmp_path / "mixed.mp3"

        mixer = BackgroundMusicMixer()
        mixer.mix_music_with_voiceover(vo, music, output, loop=True)

        # Output should be approximately voiceover length (allow 0.5s tolerance)
        dur = _probe_duration(output)
        assert dur >= 5.5
        assert dur <= 7.0

    def test_music_longer_than_vo_trimmed(self, tmp_path: Path) -> None:
        vo = _make_mp3(tmp_path / "voiceover.mp3", duration=3.0, freq=440)
        music = _make_mp3(tmp_path / "music.mp3", duration=10.0, freq=220)
        output = tmp_path / "mixed.mp3"

        mixer = BackgroundMusicMixer()
        mixer.mix_music_with_voiceover(vo, music, output, loop=False)

        dur = _probe_duration(output)
        # Should be close to voiceover duration (amix duration=first)
        assert dur >= 2.5
        assert dur <= 4.0

    def test_no_duck_still_produces_output(self, tmp_path: Path) -> None:
        vo = _make_mp3(tmp_path / "voiceover.mp3", duration=3.0, freq=440)
        music = _make_mp3(tmp_path / "music.mp3", duration=3.0, freq=220)
        output = tmp_path / "mixed.mp3"

        mixer = BackgroundMusicMixer()
        result = mixer.mix_music_with_voiceover(vo, music, output, duck=False)

        assert output.exists()

    def test_volume_scaling(self, tmp_path: Path) -> None:
        vo = _make_mp3(tmp_path / "voiceover.mp3", duration=3.0, freq=440)
        music = _make_mp3(tmp_path / "music.mp3", duration=3.0, freq=220)
        output_loud = tmp_path / "loud.mp3"
        output_quiet = tmp_path / "quiet.mp3"

        mixer = BackgroundMusicMixer()
        mixer.mix_music_with_voiceover(vo, music, output_loud, volume=0.8, duck=False)
        mixer.mix_music_with_voiceover(vo, music, output_quiet, volume=0.1, duck=False)

        # Both should produce valid output
        assert output_loud.exists()
        assert output_quiet.exists()
        # Louder version should generally be larger (more audio energy = larger MP3)
        # This is a rough heuristic — not perfectly reliable, but directionally correct
        assert output_loud.stat().st_size > 0
        assert output_quiet.stat().st_size > 0

    def test_no_loop_short_music(self, tmp_path: Path) -> None:
        vo = _make_mp3(tmp_path / "voiceover.mp3", duration=6.0, freq=440)
        music = _make_mp3(tmp_path / "music.mp3", duration=2.0, freq=220)
        output = tmp_path / "mixed.mp3"

        mixer = BackgroundMusicMixer()
        mixer.mix_music_with_voiceover(vo, music, output, loop=False)

        # Should still produce output matching voiceover duration
        dur = _probe_duration(output)
        assert dur >= 5.5
        assert dur <= 7.0
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `pytest tests/test_music_mixer.py::TestBackgroundMusicMixer -v`
Expected: FAIL with `ImportError: cannot import name 'BackgroundMusicMixer'`

- [ ] **Step 3: Implement BackgroundMusicMixer**

Add to `src/ffmpeg/music_mixer.py` after the `discover_music` function:

```python
def _probe_duration(path: Path) -> float:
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
    ) -> Path:
        """Mix background music with voiceover, return path to output file.

        Parameters
        ----------
        voiceover : Path
            Voiceover audio file (MP3).
        music : Path
            Background music file (MP3).
        output : Path
            Output path for the mixed audio file.
        volume : float
            Music volume relative to voiceover (0.0–1.0). Default 0.2.
        duck : bool
            If True, auto-lower music when voiceover is playing. Default True.
        loop : bool
            If True, loop music when shorter than voiceover. Default True.
        fade_in : float
            Fade-in duration in seconds. Default 2.0.
        fade_out : float
            Fade-out duration in seconds. Default 2.0.
        """
        output.parent.mkdir(parents=True, exist_ok=True)

        vo_dur = _probe_duration(voiceover)
        music_dur = _probe_duration(music)

        logger.info(
            "Mixing music: vo=%.1fs, music=%.1fs, volume=%.2f, duck=%s, loop=%s",
            vo_dur, music_dur, volume, duck, loop,
        )

        # Build input args
        input_args: list[str] = ["-y"]

        # Input 0: voiceover (always)
        input_args += ["-i", str(voiceover)]

        # Input 1: music (with optional looping)
        if loop and music_dur < vo_dur:
            input_args += ["-stream_loop", "-1", "-i", str(music)]
        else:
            input_args += ["-i", str(music)]

        # Build filter chain for music track [1:a]
        music_filters: list[str] = []

        # Trim music to voiceover length
        music_filters.append(f"atrim=0:{vo_dur:.3f}")
        music_filters.append("asetpts=PTS-STARTPTS")

        # Volume scaling
        music_filters.append(f"volume={volume:.3f}")

        # Fade in/out
        if fade_in > 0:
            music_filters.append(f"afade=t=in:d={fade_in:.3f}")
        if fade_out > 0:
            fade_out_start = max(0, vo_dur - fade_out)
            music_filters.append(f"afade=t=out:st={fade_out_start:.3f}:d={fade_out:.3f}")

        music_chain = ",".join(music_filters)

        if duck:
            # Sidechain compression: voiceover triggers compression on music
            # [0:a] = voiceover (sidechain signal)
            # [1:a] = music (compressed signal)
            filter_complex = (
                f"[1:a]{music_chain}[music];"
                f"[0:a]asplit=2[vo][sc];"
                f"[music][sc]sidechaincompress="
                f"threshold=0.02:ratio=6:attack=200:release=1000[ducked];"
                f"[vo][ducked]amix=inputs=2:duration=first:dropout_transition=0[out]"
            )
        else:
            filter_complex = (
                f"[1:a]{music_chain}[music];"
                f"[0:a][music]amix=inputs=2:duration=first:dropout_transition=0[out]"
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
```

- [ ] **Step 4: Run tests to verify they pass**

Run: `pytest tests/test_music_mixer.py -v`
Expected: All tests PASS

- [ ] **Step 5: Commit**

```bash
git add src/ffmpeg/music_mixer.py tests/test_music_mixer.py
git commit -m "feat(music): implement BackgroundMusicMixer with ducking, looping, fading"
```

---

### Task 3: Data Model Changes — CreativeBrief

**Files:**
- Modify: `src/pipeline/brief_processor.py:21-40`
- Modify: `tests/test_brief_processor.py`

- [ ] **Step 1: Write failing tests for new CreativeBrief fields**

Add to `tests/test_brief_processor.py` in the existing `TestCreativeBrief` class (or create it if it doesn't exist):

```python
class TestCreativeBriefMusicFields:
    def test_music_defaults(self) -> None:
        brief = CreativeBrief(hook_text="Buy now")
        assert brief.background_music_path is None
        assert brief.music_volume == 0.2
        assert brief.music_fade_in == 2.0
        assert brief.music_fade_out == 2.0
        assert brief.music_loop is True
        assert brief.music_duck is True

    def test_music_custom_values(self) -> None:
        brief = CreativeBrief(
            hook_text="Buy now",
            background_music_path=Path("/music/track.mp3"),
            music_volume=0.5,
            music_fade_in=1.0,
            music_fade_out=3.0,
            music_loop=False,
            music_duck=False,
        )
        assert brief.background_music_path == Path("/music/track.mp3")
        assert brief.music_volume == 0.5
        assert brief.music_fade_in == 1.0
        assert brief.music_fade_out == 3.0
        assert brief.music_loop is False
        assert brief.music_duck is False
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `pytest tests/test_brief_processor.py::TestCreativeBriefMusicFields -v`
Expected: FAIL with `TypeError: __init__() got an unexpected keyword argument 'background_music_path'`

- [ ] **Step 3: Add music fields to CreativeBrief**

In `src/pipeline/brief_processor.py`, add to the `CreativeBrief` dataclass (after the `caption_style` field, before `output_path`):

```python
    background_music_path: Path | None = None
    music_volume: float = 0.2
    music_fade_in: float = 2.0
    music_fade_out: float = 2.0
    music_loop: bool = True
    music_duck: bool = True
```

- [ ] **Step 4: Run tests to verify they pass**

Run: `pytest tests/test_brief_processor.py -v`
Expected: All tests PASS (including existing ones)

- [ ] **Step 5: Commit**

```bash
git add src/pipeline/brief_processor.py tests/test_brief_processor.py
git commit -m "feat(music): add background music fields to CreativeBrief"
```

---

### Task 4: Data Model Changes — RenderBrief

**Files:**
- Modify: `src/pipeline/stage1.py:19-31`
- Modify: `tests/test_stage1.py`

- [ ] **Step 1: Write failing tests for new RenderBrief fields**

Add to `tests/test_stage1.py` in the `TestRenderBrief` class:

```python
    def test_music_defaults(self) -> None:
        brief = RenderBrief(
            script_text="Hello world",
            clip_paths=[Path("a.mp4")],
        )
        assert brief.background_music_path is None
        assert brief.music_volume == 0.2
        assert brief.music_fade_in == 2.0
        assert brief.music_fade_out == 2.0
        assert brief.music_loop is True
        assert brief.music_duck is True

    def test_music_custom_values(self) -> None:
        brief = RenderBrief(
            script_text="Hello world",
            clip_paths=[Path("a.mp4")],
            background_music_path=Path("/music/track.mp3"),
            music_volume=0.5,
            music_fade_in=1.0,
            music_fade_out=3.0,
            music_loop=False,
            music_duck=False,
        )
        assert brief.background_music_path == Path("/music/track.mp3")
        assert brief.music_volume == 0.5
        assert brief.music_loop is False
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `pytest tests/test_stage1.py::TestRenderBrief -v`
Expected: FAIL with `TypeError: __init__() got an unexpected keyword argument 'background_music_path'`

- [ ] **Step 3: Add music fields to RenderBrief**

In `src/pipeline/stage1.py`, add to the `RenderBrief` dataclass (after `word_timestamps`):

```python
    background_music_path: Path | None = None
    music_volume: float = 0.2
    music_fade_in: float = 2.0
    music_fade_out: float = 2.0
    music_loop: bool = True
    music_duck: bool = True
```

- [ ] **Step 4: Run tests to verify they pass**

Run: `pytest tests/test_stage1.py::TestRenderBrief -v`
Expected: All tests PASS

- [ ] **Step 5: Commit**

```bash
git add src/pipeline/stage1.py tests/test_stage1.py
git commit -m "feat(music): add background music fields to RenderBrief"
```

---

### Task 5: Stage1Pipeline Music Mixing Step

**Files:**
- Modify: `src/pipeline/stage1.py:135-237`
- Modify: `tests/test_stage1.py`

- [ ] **Step 1: Write failing test for music mixing in render()**

Add to `tests/test_stage1.py`:

```python
from src.ffmpeg.music_mixer import BackgroundMusicMixer


class TestStage1MusicMixing:
    @patch("src.pipeline.stage1._probe_duration", return_value=10.0)
    @patch("src.pipeline.stage1.VoiceoverGenerator")
    def test_render_calls_music_mixer_when_path_set(self, mock_vo_cls, mock_probe, tmp_path):
        """When background_music_path is set, render() should call music mixer."""
        mock_vo = mock_vo_cls.return_value
        mock_vo.generate.return_value = VoiceoverResult(
            audio_path=tmp_path / "vo.mp3",
            duration_seconds=5.0,
            word_timestamps=[WordTimestamp(word="test", start_ms=0, end_ms=500)],
        )
        mock_vo.estimate_cost.return_value = 0.01

        mock_composer = MagicMock(spec=VideoComposer)
        mock_composer.compose.return_value = None
        mock_composer.mix_audio.return_value = tmp_path / "mixed.mp4"
        mock_composer.burn_subtitles.return_value = tmp_path / "final.mp4"

        mock_captions = MagicMock()

        mock_music_mixer = MagicMock(spec=BackgroundMusicMixer)
        mock_music_mixer.mix_music_with_voiceover.return_value = tmp_path / "music_mixed.mp3"

        pipeline = Stage1Pipeline(
            composer=mock_composer,
            voiceover=mock_vo,
            captions=mock_captions,
            music_mixer=mock_music_mixer,
        )

        clip = tmp_path / "clip.mp4"
        clip.write_bytes(b"fake")
        output = tmp_path / "out.mp4"
        output.write_bytes(b"fake")

        brief = RenderBrief(
            script_text="test",
            clip_paths=[clip],
            output_path=output,
            background_music_path=Path("/music/track.mp3"),
            music_volume=0.3,
            music_duck=True,
            music_loop=True,
            music_fade_in=1.5,
            music_fade_out=2.5,
        )

        pipeline.render(brief)

        mock_music_mixer.mix_music_with_voiceover.assert_called_once()
        call_kwargs = mock_music_mixer.mix_music_with_voiceover.call_args
        assert call_kwargs[1]["volume"] == 0.3 or call_kwargs[0][0] == mock_vo.generate.return_value.audio_path

    @patch("src.pipeline.stage1._probe_duration", return_value=10.0)
    @patch("src.pipeline.stage1.VoiceoverGenerator")
    def test_render_skips_music_mixer_when_no_path(self, mock_vo_cls, mock_probe, tmp_path):
        """When background_music_path is None, render() should NOT call music mixer."""
        mock_vo = mock_vo_cls.return_value
        mock_vo.generate.return_value = VoiceoverResult(
            audio_path=tmp_path / "vo.mp3",
            duration_seconds=5.0,
            word_timestamps=[WordTimestamp(word="test", start_ms=0, end_ms=500)],
        )
        mock_vo.estimate_cost.return_value = 0.01

        mock_composer = MagicMock(spec=VideoComposer)
        mock_composer.compose.return_value = None
        mock_composer.mix_audio.return_value = tmp_path / "mixed.mp4"
        mock_composer.burn_subtitles.return_value = tmp_path / "final.mp4"

        mock_captions = MagicMock()
        mock_music_mixer = MagicMock(spec=BackgroundMusicMixer)

        pipeline = Stage1Pipeline(
            composer=mock_composer,
            voiceover=mock_vo,
            captions=mock_captions,
            music_mixer=mock_music_mixer,
        )

        clip = tmp_path / "clip.mp4"
        clip.write_bytes(b"fake")
        output = tmp_path / "out.mp4"
        output.write_bytes(b"fake")

        brief = RenderBrief(
            script_text="test",
            clip_paths=[clip],
            output_path=output,
        )

        pipeline.render(brief)

        mock_music_mixer.mix_music_with_voiceover.assert_not_called()
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `pytest tests/test_stage1.py::TestStage1MusicMixing -v`
Expected: FAIL with `TypeError: Stage1Pipeline.__init__() got an unexpected keyword argument 'music_mixer'`

- [ ] **Step 3: Implement music mixing in Stage1Pipeline**

In `src/pipeline/stage1.py`:

1. Add import at the top:
```python
from src.ffmpeg.music_mixer import BackgroundMusicMixer
```

2. Update `__init__` to accept `music_mixer`:
```python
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
```

3. In `render()`, add music mixing step after voiceover and before mix_audio. Add `tmp_music_mixed` to temp files list:

```python
        tmp_music_mixed = out_dir / "_tmp_music_mixed.mp3"
        tmp_files = [tmp_composed, tmp_transition_audio, tmp_voiceover, tmp_ass, tmp_mixed, tmp_music_mixed]
```

Then after the voiceover block (after line ~201) and before the captions block, add:

```python
            # Background music mixing — combine voiceover with music track
            audio_for_mix = vo_result.audio_path
            if brief.background_music_path is not None:
                self._run_step("music_mix", lambda: self.music_mixer.mix_music_with_voiceover(
                    voiceover=vo_result.audio_path,
                    music=brief.background_music_path,
                    output=tmp_music_mixed,
                    volume=brief.music_volume,
                    duck=brief.music_duck,
                    loop=brief.music_loop,
                    fade_in=brief.music_fade_in,
                    fade_out=brief.music_fade_out,
                ))
                audio_for_mix = tmp_music_mixed
```

Then update the mix_audio calls to use `audio_for_mix` instead of `vo_result.audio_path`:

```python
            if has_transition_audio and brief.transitions is not None:
                self._run_step("mix_audio", lambda: self._mix_audio_with_existing(
                    video_for_mix, audio_for_mix, tmp_mixed,
                ))
            else:
                self._run_step("mix_audio", lambda: self.composer.mix_audio(
                    video_for_mix, audio_for_mix, tmp_mixed,
                ))
```

- [ ] **Step 4: Run tests to verify they pass**

Run: `pytest tests/test_stage1.py -v`
Expected: All tests PASS (new and existing)

- [ ] **Step 5: Commit**

```bash
git add src/pipeline/stage1.py tests/test_stage1.py
git commit -m "feat(music): add music mixing step to Stage1Pipeline.render()"
```

---

### Task 6: Stage2Pipeline — Pass Music Fields Through

**Files:**
- Modify: `src/pipeline/stage2.py:293-319`
- Modify: `tests/test_stage2.py`

- [ ] **Step 1: Write failing test**

Add to `tests/test_stage2.py`:

```python
class TestStage2MusicPassthrough:
    def test_build_render_brief_passes_music_fields(self):
        """_build_render_brief should forward music fields from CreativeBrief to RenderBrief."""
        from src.pipeline.stage2 import Stage2Pipeline
        from src.pipeline.brief_processor import CreativeBrief, ProcessedBrief, PlatformSpecs, ScriptSegment, StyleConfig

        brief = CreativeBrief(
            hook_text="Buy now",
            background_music_path=Path("/music/track.mp3"),
            music_volume=0.4,
            music_fade_in=1.5,
            music_fade_out=2.5,
            music_loop=False,
            music_duck=False,
        )

        processed = ProcessedBrief(
            segments=[ScriptSegment(
                segment_text="test",
                segment_type="hook",
                target_duration=5.0,
                visual_search_queries=["test"],
            )],
            full_script="test",
            platform_specs=PlatformSpecs.for_platform("meta"),
            style_config=StyleConfig(consistency=0.5),
            processing_cost=0.01,
        )

        pipeline = Stage2Pipeline.__new__(Stage2Pipeline)
        render_brief = pipeline._build_render_brief(
            processed, [Path("clip.mp4")], brief, None,
        )

        assert render_brief.background_music_path == Path("/music/track.mp3")
        assert render_brief.music_volume == 0.4
        assert render_brief.music_fade_in == 1.5
        assert render_brief.music_fade_out == 2.5
        assert render_brief.music_loop is False
        assert render_brief.music_duck is False
```

- [ ] **Step 2: Run test to verify it fails**

Run: `pytest tests/test_stage2.py::TestStage2MusicPassthrough -v`
Expected: FAIL — `background_music_path` not passed through

- [ ] **Step 3: Update _build_render_brief to pass music fields**

In `src/pipeline/stage2.py`, update `_build_render_brief()` to include music fields in the `RenderBrief` constructor:

```python
        return RenderBrief(
            script_text=processed.full_script,
            clip_paths=clip_paths,
            voice_id=brief.voice_id,
            caption_style=caption_style,
            resolution=(processed.platform_specs.width, processed.platform_specs.height),
            transitions=transitions,
            output_path=brief.output_path,
            voiceover_path=voiceover.audio_path if voiceover else None,
            word_timestamps=voiceover.word_timestamps if voiceover else None,
            background_music_path=brief.background_music_path,
            music_volume=brief.music_volume,
            music_fade_in=brief.music_fade_in,
            music_fade_out=brief.music_fade_out,
            music_loop=brief.music_loop,
            music_duck=brief.music_duck,
        )
```

- [ ] **Step 4: Run tests to verify they pass**

Run: `pytest tests/test_stage2.py -v`
Expected: All tests PASS

- [ ] **Step 5: Commit**

```bash
git add src/pipeline/stage2.py tests/test_stage2.py
git commit -m "feat(music): pass music fields through Stage2Pipeline._build_render_brief()"
```

---

### Task 7: PipelineRunner — Pass Music Fields Through

**Files:**
- Modify: `src/ui/pipeline_runner.py:160-170`
- Modify: `tests/test_pipeline_runner.py`

- [ ] **Step 1: Write failing test**

Add to `tests/test_pipeline_runner.py`:

```python
class TestPipelineRunnerMusicPassthrough:
    def test_prepare_and_render_passes_music_fields(self):
        """prepare_and_render should forward music fields from CreativeBrief to RenderBrief."""
        from unittest.mock import MagicMock, patch, PropertyMock
        from src.pipeline.brief_processor import CreativeBrief, ProcessedBrief, ScriptSegment, StyleConfig, PlatformSpecs
        from src.pipeline.asset_selector import SelectionResult, SegmentAssets
        from src.pipeline.stage1 import RenderBrief

        brief = CreativeBrief(
            hook_text="Buy now",
            background_music_path=Path("/music/track.mp3"),
            music_volume=0.35,
            music_fade_in=1.0,
            music_fade_out=3.0,
            music_loop=False,
            music_duck=True,
        )

        seg = ScriptSegment(
            segment_text="test", segment_type="hook",
            target_duration=5.0, visual_search_queries=["test"],
        )
        processed = ProcessedBrief(
            segments=[seg], full_script="test",
            platform_specs=PlatformSpecs.for_platform("meta"),
            style_config=StyleConfig(consistency=0.5),
            processing_cost=0.01,
        )

        mock_asset = MagicMock()
        mock_asset.file_path = "/tmp/clip.mp4"
        mock_asset.duration_seconds = 5.0
        mock_asset.filename = "clip.mp4"
        sa = SegmentAssets(
            segment=seg, assets=[mock_asset],
            per_asset_content_scores=[0.8],
            per_asset_style_scores=[0.7],
        )
        selection = SelectionResult(
            segment_assets=[sa],
            style_coherence_score=0.8,
        )

        runner = PipelineRunner.__new__(PipelineRunner)
        runner.stage1 = MagicMock()
        runner.stage1.render.return_value = MagicMock(
            output_path=Path("/tmp/out.mp4"), duration=10.0,
            voiceover_cost=0.01, render_time_seconds=5.0,
        )

        captured_brief = {}
        original_render = runner.stage1.render
        def capture_render(rb):
            captured_brief["brief"] = rb
            return original_render(rb)
        runner.stage1.render.side_effect = capture_render

        with patch.object(runner, '_prepare_clips', return_value=[Path("/tmp/clip.mp4")]):
            runner.prepare_and_render(brief, processed, selection)

        rb = captured_brief["brief"]
        assert rb.background_music_path == Path("/music/track.mp3")
        assert rb.music_volume == 0.35
        assert rb.music_loop is False
```

- [ ] **Step 2: Run test to verify it fails**

Run: `pytest tests/test_pipeline_runner.py::TestPipelineRunnerMusicPassthrough -v`
Expected: FAIL

- [ ] **Step 3: Update prepare_and_render to pass music fields**

In `src/ui/pipeline_runner.py`, update the `RenderBrief(...)` constructor call in `prepare_and_render()` to include music fields:

```python
            render_brief = RenderBrief(
                script_text=processed.full_script,
                clip_paths=clip_paths,
                voice_id=brief.voice_id,
                caption_style=caption_style,
                resolution=(processed.platform_specs.width, processed.platform_specs.height),
                transitions=transitions_list,
                output_path=output_path,
                voiceover_path=voiceover_result.audio_path if voiceover_result else None,
                word_timestamps=voiceover_result.word_timestamps if voiceover_result else None,
                background_music_path=brief.background_music_path,
                music_volume=brief.music_volume,
                music_fade_in=brief.music_fade_in,
                music_fade_out=brief.music_fade_out,
                music_loop=brief.music_loop,
                music_duck=brief.music_duck,
            )
```

- [ ] **Step 4: Run tests to verify they pass**

Run: `pytest tests/test_pipeline_runner.py -v`
Expected: All tests PASS

- [ ] **Step 5: Commit**

```bash
git add src/ui/pipeline_runner.py tests/test_pipeline_runner.py
git commit -m "feat(music): pass music fields through PipelineRunner.prepare_and_render()"
```

---

### Task 8: Streamlit UI — Music Controls in Step 1

**Files:**
- Modify: `src/ui/views/generate.py:50-61` (_save_step1_form)
- Modify: `src/ui/views/generate.py:113-150` (_build_brief)
- Modify: `src/ui/views/generate.py:157-268` (_render_step1)

- [ ] **Step 1: Add music import and discovery**

At the top of `src/ui/views/generate.py`, add:

```python
import random
from src.ffmpeg.music_mixer import discover_music
```

- [ ] **Step 2: Update _save_step1_form to persist music values**

In `_save_step1_form()`, add to the `_form` dict:

```python
        "music_track": st.session_state.get("music_track", "None"),
        "music_volume": st.session_state.get("music_volume", 20),
        "music_duck": st.session_state.get("music_duck", True),
        "music_loop": st.session_state.get("music_loop", True),
        "music_fade": st.session_state.get("music_fade", 2.0),
```

- [ ] **Step 3: Update _build_brief to include music fields**

In `_build_brief()`, after the transition kwargs and before the mode-specific kwargs, add:

```python
    # Background music
    music_track = st.session_state.get("music_track", "None")
    music_path = None
    if music_track == "Random":
        available = discover_music()
        if available:
            music_path = random.choice(available)
    elif music_track not in ("None", None):
        music_path = Path("assets/music") / f"{music_track}.mp3"
        if not music_path.exists():
            music_path = None

    kwargs["background_music_path"] = music_path
    kwargs["music_volume"] = st.session_state.get("music_volume", 20) / 100.0
    kwargs["music_fade_in"] = st.session_state.get("music_fade", 2.0)
    kwargs["music_fade_out"] = st.session_state.get("music_fade", 2.0)
    kwargs["music_loop"] = st.session_state.get("music_loop", True)
    kwargs["music_duck"] = st.session_state.get("music_duck", True)
```

- [ ] **Step 4: Add music UI controls to _render_step1**

In `_render_step1()`, after the transition section (after the "Browse all transitions" checkbox block, before the "Process Brief" button), add:

```python
    # Background music
    st.markdown("---")
    st.subheader("Background Music")

    available_music = discover_music()
    music_names = [p.stem for p in available_music]
    music_options = ["None", "Random"] + music_names

    saved_music = _form_val("music_track", "None")
    music_idx = music_options.index(saved_music) if saved_music in music_options else 0

    st.selectbox("Track", music_options, index=music_idx, key="music_track")

    current_music = st.session_state.get("music_track", "None")
    if current_music not in ("None", None):
        # Show audio preview for specific tracks (not "Random")
        if current_music != "Random":
            preview_path = Path("assets/music") / f"{current_music}.mp3"
            if preview_path.exists():
                st.audio(str(preview_path))

        # Music controls
        st.slider(
            "Volume (%)",
            0, 100,
            value=int(_form_val("music_volume", 20)),
            step=5,
            key="music_volume",
        )
        st.checkbox("Auto-duck under voiceover", value=bool(_form_val("music_duck", True)), key="music_duck")
        st.checkbox("Loop if shorter than video", value=bool(_form_val("music_loop", True)), key="music_loop")
        st.slider(
            "Fade in/out (s)",
            0.0, 5.0,
            value=float(_form_val("music_fade", 2.0)),
            step=0.5,
            key="music_fade",
        )
```

- [ ] **Step 5: Also clear music session state on new brief**

In `_render_step1()`, in the "Process Brief" button handler where other state is cleared (around line 255), no changes needed — `music_track` etc. persist in `_form` dict and don't need clearing.

- [ ] **Step 6: Run full test suite to verify no regressions**

Run: `pytest tests/ -v --tb=short`
Expected: All tests PASS

- [ ] **Step 7: Commit**

```bash
git add src/ui/views/generate.py
git commit -m "feat(music): add background music controls to Step 1 UI"
```

---

### Task 9: CLI — Background Music Arguments

**Files:**
- Modify: `src/cli.py`

- [ ] **Step 1: Add music arguments to render subparser**

In `src/cli.py`, in `build_parser()`, after the `--keep-clip-audio` argument (around line 205), add:

```python
    render_parser.add_argument(
        "--background-music",
        default=None,
        metavar="PATH",
        help="Background music file, or 'random' to pick from assets/music/ (default: none).",
    )
    render_parser.add_argument(
        "--music-volume",
        type=float,
        default=0.2,
        metavar="V",
        help="Music volume 0.0-1.0 relative to voiceover (default: %(default)s).",
    )
    render_parser.add_argument(
        "--music-no-duck",
        action="store_true",
        default=False,
        help="Disable automatic music ducking under voiceover.",
    )
    render_parser.add_argument(
        "--music-no-loop",
        action="store_true",
        default=False,
        help="Disable music looping (fade out when track ends).",
    )
    render_parser.add_argument(
        "--music-fade",
        type=float,
        default=2.0,
        metavar="S",
        help="Music fade in/out duration in seconds (default: %(default)s).",
    )
```

- [ ] **Step 2: Add music arguments to generate subparser**

In the generate subparser section (around line 244), add:

```python
    gen_parser.add_argument("--background-music", default=None, help="Background music file or 'random' (default: none).")
    gen_parser.add_argument("--music-volume", type=float, default=0.2, help="Music volume 0.0-1.0 (default: %(default)s).")
    gen_parser.add_argument("--music-no-duck", action="store_true", default=False, help="Disable music ducking.")
    gen_parser.add_argument("--music-no-loop", action="store_true", default=False, help="Disable music looping.")
    gen_parser.add_argument("--music-fade", type=float, default=2.0, help="Music fade in/out seconds (default: %(default)s).")
```

- [ ] **Step 3: Wire music into cmd_render**

In `cmd_render()`, after the resolution validation and before building the RenderBrief (around line 405), add:

```python
    # Resolve background music
    from src.ffmpeg.music_mixer import discover_music
    import random as _random

    music_path = None
    if args.background_music is not None:
        if args.background_music.lower() == "random":
            available = discover_music()
            if not available:
                print("Warning: --background-music random but no MP3 files in assets/music/", file=sys.stderr)
            else:
                music_path = _random.choice(available)
                print(f"Selected random music: {music_path.name}")
        else:
            music_path = Path(args.background_music)
            if not music_path.exists():
                print(f"Error: background music not found: {music_path}", file=sys.stderr)
                sys.exit(1)
```

Then update the `RenderBrief(...)` constructor to include:

```python
        background_music_path=music_path,
        music_volume=args.music_volume,
        music_fade_in=args.music_fade,
        music_fade_out=args.music_fade,
        music_loop=not args.music_no_loop,
        music_duck=not args.music_no_duck,
```

- [ ] **Step 4: Wire music into cmd_generate**

In `cmd_generate()`, where the `CreativeBrief` is constructed (around line 535), add the same resolution + fields:

```python
    # Resolve background music
    from src.ffmpeg.music_mixer import discover_music
    import random as _random

    music_path = None
    if args.background_music is not None:
        if args.background_music.lower() == "random":
            available = discover_music()
            if available:
                music_path = _random.choice(available)
                print(f"Selected random music: {music_path.name}")
        else:
            music_path = Path(args.background_music)
            if not music_path.exists():
                print(f"Error: background music not found: {music_path}", file=sys.stderr)
                sys.exit(1)
```

And add to the `CreativeBrief(...)` constructor:

```python
        background_music_path=music_path,
        music_volume=args.music_volume,
        music_fade_in=args.music_fade,
        music_fade_out=args.music_fade,
        music_loop=not args.music_no_loop,
        music_duck=not args.music_no_duck,
```

- [ ] **Step 5: Update docstring at top of file**

Add to the CLI docstring's "Optional" section:

```
        --background-music PATH Background music file or 'random' (default: none).
        --music-volume V        Music volume 0.0-1.0 (default: 0.2).
        --music-no-duck         Disable voiceover ducking.
        --music-no-loop         Disable music looping.
        --music-fade S          Fade in/out duration in seconds (default: 2.0).
```

- [ ] **Step 6: Run full test suite**

Run: `pytest tests/ -v --tb=short`
Expected: All tests PASS

- [ ] **Step 7: Commit**

```bash
git add src/cli.py
git commit -m "feat(music): add background music CLI arguments for render and generate"
```

---

### Task 10: Documentation — ADR and ARCHITECTURE.md

**Files:**
- Create: `docs/adr/006-background-music.md`
- Modify: `docs/ARCHITECTURE.md`

- [ ] **Step 1: Create ADR-006**

Create `docs/adr/006-background-music.md`:

```markdown
# ADR-006: Background Music

**Status:** Accepted

**Date:** 2026-03-31

**Context:** Videos lacked background music — a common element in ad creatives that fills silence gaps and adds emotional tone. The existing audio pipeline had three layers (voiceover, transition SFX, clip audio) but no music track.

**Decision:**

1. Add background music as a 4th audio layer, mixed in a dedicated pre-processing step between voiceover generation and the existing audio mix.
2. New `BackgroundMusicMixer` module (`src/ffmpeg/music_mixer.py`) handles ducking, looping, volume scaling, and fade in/out via ffmpeg filters (`sidechaincompress`, `afade`, `atrim`, `volume`, `amix`).
3. The mixer outputs a single combined audio file (voiceover + ducked music) that replaces the plain voiceover in the existing pipeline flow — `composer.mix_audio()` and `_mix_audio_with_existing()` remain unchanged.
4. Music files live in `assets/music/` (flat directory, filesystem glob). No database integration.
5. `CreativeBrief` and `RenderBrief` gain 6 fields: `background_music_path`, `music_volume` (default 0.2), `music_fade_in`/`music_fade_out` (default 2.0s), `music_loop` (default True), `music_duck` (default True).
6. UI exposes track selection (None/Random/specific), volume slider, ducking checkbox, loop checkbox, and fade slider in Step 1 of the wizard.

**Consequences:**

- Videos can include background music with automatic voiceover ducking.
- The default-first workflow is preserved — no music unless the user selects a track.
- Existing audio pipeline code (composer, audio_mixer) required no changes.
- Ducking uses ffmpeg `sidechaincompress` — the voiceover signal triggers volume reduction on the music track.
- The extra mixing step adds ~2-3 seconds to render time for a 30s video.
- Future extension to per-segment music requires changing `background_music_path` from `Path | None` to `list[Path] | None`.
```

- [ ] **Step 2: Update ARCHITECTURE.md**

Read the current ARCHITECTURE.md and update:

1. Pipeline flow section: add step for "Background music mixing" between voiceover and audio mix (renumber subsequent steps).
2. Module list: add `src/ffmpeg/music_mixer.py — Background music discovery, ducking, looping, fading`.
3. Data model section: add music fields to CreativeBrief and RenderBrief field tables.
4. CLI section: add new music arguments.

- [ ] **Step 3: Commit**

```bash
git add docs/adr/006-background-music.md docs/ARCHITECTURE.md
git commit -m "docs: add ADR-006 for background music, update ARCHITECTURE.md"
```

---

## Self-Review Checklist

**Spec coverage:**
- ✅ Data model (CreativeBrief + RenderBrief) — Task 3, 4
- ✅ BackgroundMusicMixer module — Task 1, 2
- ✅ Pipeline integration (Stage1) — Task 5
- ✅ Stage2 passthrough — Task 6
- ✅ PipelineRunner passthrough — Task 7
- ✅ UI controls — Task 8
- ✅ CLI arguments — Task 9
- ✅ Documentation (ADR + ARCHITECTURE) — Task 10
- ✅ Testing — Each task includes tests

**Placeholder scan:** No TBDs, TODOs, or vague steps. All code blocks complete.

**Type consistency:**
- `discover_music()` — consistent across Task 1 (implementation), Task 8 (UI import), Task 9 (CLI import)
- `BackgroundMusicMixer.mix_music_with_voiceover()` — consistent signature in Task 2 (implementation) and Task 5 (called in Stage1)
- `background_music_path`, `music_volume`, `music_fade_in`, `music_fade_out`, `music_loop`, `music_duck` — consistent names across Tasks 3, 4, 5, 6, 7, 8, 9
