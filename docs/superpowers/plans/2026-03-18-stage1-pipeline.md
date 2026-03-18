# Stage1 Pipeline Implementation Plan

> **For agentic workers:** REQUIRED: Use superpowers:subagent-driven-development (if subagents available) or superpowers:executing-plans to implement this plan. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Create `Stage1Pipeline` — an orchestrator that wires `VideoComposer`, `VoiceoverGenerator`, and `CaptionGenerator` into a single `render()` call producing a final video with voiceover and burned-in subtitles.

**Architecture:** Pipeline class with dependency injection (constructor accepts optional instances of each component). Two new ffmpeg methods (`mix_audio`, `burn_subtitles`) added to `VideoComposer`. Integration test uses mocked voiceover with real ffmpeg.

**Tech Stack:** Python dataclasses, subprocess (ffmpeg/ffprobe), existing project modules.

**Spec:** `docs/superpowers/specs/2026-03-18-stage1-pipeline-design.md`

---

### Task 1: Add `mix_audio()` and `burn_subtitles()` to VideoComposer

**Files:**
- Modify: `src/ffmpeg/composer.py` (append two methods after `_compose_with_transitions`)

- [x] **Step 1: Write failing tests for mix_audio and burn_subtitles**

Create `tests/test_composer_audio.py`:

```python
import subprocess
from pathlib import Path

from tests.conftest import ffprobe_info, make_clip, requires_ffmpeg

from src.ffmpeg.composer import VideoComposer


def _make_silent_audio(path: Path, duration: float = 2.0) -> Path:
    subprocess.run(
        [
            "ffmpeg", "-y", "-f", "lavfi", "-i",
            f"anullsrc=r=44100:cl=stereo",
            "-t", str(duration), "-c:a", "libmp3lame", str(path),
        ],
        capture_output=True, check=True,
    )
    return path


@requires_ffmpeg
class TestMixAudio:
    def test_mix_audio_produces_output(self, tmp_path: Path) -> None:
        video = make_clip(tmp_path / "video.mp4", "blue", duration=2, audio=False)
        audio = _make_silent_audio(tmp_path / "audio.mp3")
        output = tmp_path / "mixed.mp4"

        composer = VideoComposer()
        result = composer.mix_audio(video, audio, output)

        assert result == output
        assert output.exists()
        assert output.stat().st_size > 0
        info = ffprobe_info(output)
        streams = info["streams"]
        has_audio = any(s["codec_type"] == "audio" for s in streams)
        assert has_audio

    def test_mix_audio_creates_parent_dirs(self, tmp_path: Path) -> None:
        video = make_clip(tmp_path / "video.mp4", "blue", duration=2, audio=False)
        audio = _make_silent_audio(tmp_path / "audio.mp3")
        output = tmp_path / "sub" / "dir" / "mixed.mp4"

        composer = VideoComposer()
        result = composer.mix_audio(video, audio, output)
        assert result == output
        assert output.exists()


@requires_ffmpeg
class TestBurnSubtitles:
    def test_burn_subtitles_produces_output(self, tmp_path: Path) -> None:
        video = make_clip(tmp_path / "video.mp4", "red", duration=2)
        ass_file = tmp_path / "test.ass"
        ass_file.write_text(
            "[Script Info]\nTitle: Test\nScriptType: v4.00+\n"
            "PlayResX: 1080\nPlayResY: 1920\n\n"
            "[V4+ Styles]\nFormat: Name, Fontname, Fontsize, PrimaryColour, "
            "SecondaryColour, OutlineColour, BackColour, Bold, Italic, "
            "Underline, StrikeOut, ScaleX, ScaleY, Spacing, Angle, "
            "BorderStyle, Outline, Shadow, Alignment, MarginL, MarginR, MarginV, Encoding\n"
            "Style: Default,Arial,24,&H00FFFFFF,&H00FFFFFF,&H00000000,"
            "&H00000000,0,0,0,0,100,100,0,0,1,2,0,2,0,0,40,1\n\n"
            "[Events]\nFormat: Layer, Start, End, Style, Name, MarginL, "
            "MarginR, MarginV, Effect, Text\n"
            "Dialogue: 0,0:00:00.00,0:00:02.00,Default,,0,0,0,,Hello world\n",
            encoding="utf-8",
        )
        output = tmp_path / "burned.mp4"

        composer = VideoComposer()
        result = composer.burn_subtitles(video, ass_file, output)

        assert result == output
        assert output.exists()
        assert output.stat().st_size > 0
```

- [x] **Step 2: Run tests to verify they fail**

Run: `poetry run pytest tests/test_composer_audio.py -v`
Expected: FAIL with `AttributeError: 'VideoComposer' object has no attribute 'mix_audio'`

- [x] **Step 3: Implement mix_audio and burn_subtitles**

Append to `src/ffmpeg/composer.py` inside the `VideoComposer` class (after `_compose_with_transitions`):

```python
    def mix_audio(self, video: Path, audio: Path, output: Path) -> Path:
        """Overlay audio onto video, replacing any existing audio."""
        self._check_ffmpeg()
        output.parent.mkdir(parents=True, exist_ok=True)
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
```

- [x] **Step 4: Run tests to verify they pass**

Run: `poetry run pytest tests/test_composer_audio.py -v`
Expected: 3 PASSED

- [x] **Step 5: Commit**

```bash
git add src/ffmpeg/composer.py tests/test_composer_audio.py
git commit -m "feat: add mix_audio and burn_subtitles to VideoComposer"
```

---

### Task 2: Create RenderBrief, RenderResult dataclasses and Stage1Pipeline skeleton

**Files:**
- Create: `src/pipeline/stage1.py`
- Modify: `src/pipeline/__init__.py`

- [x] **Step 1: Write failing tests for dataclasses and constructor**

Create `tests/test_stage1.py` with initial tests:

```python
from pathlib import Path
from unittest.mock import MagicMock, patch

from src.captions.ass_generator import CaptionStyle
from src.ffmpeg.composer import VideoComposer
from src.ffmpeg.transitions import TransitionEffect, TransitionType
from src.pipeline.stage1 import RenderBrief, RenderResult, Stage1Pipeline
from src.voiceover.elevenlabs_tts import VoiceoverGenerator


class TestRenderBrief:
    def test_defaults(self) -> None:
        brief = RenderBrief(
            script_text="Hello world",
            clip_paths=[Path("a.mp4")],
        )
        assert brief.voice_id == "default"
        assert brief.caption_style.font_name == "Montserrat Bold"
        assert brief.resolution == (1080, 1920)
        assert brief.transition is None
        assert brief.output_path == Path("output/final.mp4")

    def test_custom_values(self) -> None:
        brief = RenderBrief(
            script_text="Test",
            clip_paths=[Path("a.mp4"), Path("b.mp4")],
            voice_id="abc123",
            caption_style=CaptionStyle.YELLOW_HIGHLIGHT,
            resolution=(720, 1280),
            transition=TransitionEffect(name=TransitionType.FADE, duration=1.0),
            output_path=Path("out/test.mp4"),
        )
        assert brief.voice_id == "abc123"
        assert brief.resolution == (720, 1280)
        assert brief.transition.name == TransitionType.FADE


class TestRenderResult:
    def test_fields(self) -> None:
        result = RenderResult(
            output_path=Path("out.mp4"),
            duration=10.5,
            voiceover_cost=0.03,
            render_time_seconds=5.2,
        )
        assert result.duration == 10.5
        assert result.voiceover_cost == 0.03


class TestStage1PipelineInit:
    @patch("src.pipeline.stage1.VoiceoverGenerator")
    def test_default_init(self, mock_vo_cls) -> None:
        pipeline = Stage1Pipeline()
        assert isinstance(pipeline.composer, VideoComposer)
        mock_vo_cls.assert_called_once()

    def test_injected_dependencies(self) -> None:
        mock_composer = MagicMock(spec=VideoComposer)
        mock_vo = MagicMock(spec=VoiceoverGenerator)
        pipeline = Stage1Pipeline(composer=mock_composer, voiceover=mock_vo)
        assert pipeline.composer is mock_composer
        assert pipeline.voiceover is mock_vo
```

- [x] **Step 2: Run tests to verify they fail**

Run: `poetry run pytest tests/test_stage1.py -v`
Expected: FAIL with `ModuleNotFoundError: No module named 'src.pipeline.stage1'`

- [x] **Step 3: Implement dataclasses and constructor**

Create `src/pipeline/stage1.py`:

```python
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
```

Update `src/pipeline/__init__.py`:

```python
from src.pipeline.stage1 import RenderBrief, RenderResult, Stage1Pipeline

__all__ = ["Stage1Pipeline", "RenderBrief", "RenderResult"]
```

- [x] **Step 4: Run tests to verify they pass**

Run: `poetry run pytest tests/test_stage1.py -v`
Expected: 4 PASSED

- [x] **Step 5: Commit**

```bash
git add src/pipeline/stage1.py src/pipeline/__init__.py tests/test_stage1.py
git commit -m "feat: add RenderBrief, RenderResult, Stage1Pipeline skeleton"
```

---

### Task 3: Implement render() validation

**Files:**
- Modify: `src/pipeline/stage1.py` (add validation in `render()`)
- Modify: `tests/test_stage1.py` (add validation tests)

- [x] **Step 1: Write failing validation tests**

Add to `tests/test_stage1.py`:

```python
import pytest


class TestRenderValidation:
    def test_empty_clips_raises(self) -> None:
        pipeline = Stage1Pipeline()
        brief = RenderBrief(script_text="Hello", clip_paths=[])
        with pytest.raises(ValueError, match="No clips"):
            pipeline.render(brief)

    def test_empty_script_raises(self) -> None:
        pipeline = Stage1Pipeline()
        brief = RenderBrief(script_text="", clip_paths=[Path("a.mp4")])
        with pytest.raises(ValueError, match="script_text"):
            pipeline.render(brief)

    def test_missing_clip_raises(self) -> None:
        pipeline = Stage1Pipeline()
        brief = RenderBrief(
            script_text="Hello",
            clip_paths=[Path("/nonexistent/clip.mp4")],
        )
        with pytest.raises(ValueError, match="not found"):
            pipeline.render(brief)
```

- [x] **Step 2: Run tests to verify they fail**

Run: `poetry run pytest tests/test_stage1.py::TestRenderValidation -v`
Expected: FAIL (no `render` method)

- [x] **Step 3: Implement render() with validation only**

Add to `Stage1Pipeline` in `src/pipeline/stage1.py`:

```python
    def render(self, brief: RenderBrief) -> RenderResult:
        """Execute the full Stage 1 pipeline."""
        if not brief.clip_paths:
            raise ValueError("No clips provided")
        if not brief.script_text:
            raise ValueError("script_text must not be empty")
        for clip in brief.clip_paths:
            if not clip.exists():
                raise ValueError(f"Clip not found: {clip}")

        raise NotImplementedError("Pipeline steps not yet implemented")
```

- [x] **Step 4: Run tests to verify they pass**

Run: `poetry run pytest tests/test_stage1.py::TestRenderValidation -v`
Expected: 3 PASSED

- [x] **Step 5: Commit**

```bash
git add src/pipeline/stage1.py tests/test_stage1.py
git commit -m "feat: add render() validation to Stage1Pipeline"
```

---

### Task 4: Implement full render() pipeline

**Files:**
- Modify: `src/pipeline/stage1.py` (replace validation-only `render()` with full implementation)

- [x] **Step 1: Implement the full render() method**

Replace the `render()` method in `src/pipeline/stage1.py`. Uses per-step try/except for reliable error attribution:

```python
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
```

- [x] **Step 2: Run all tests**

Run: `poetry run pytest tests/test_stage1.py -v`
Expected: All previous tests still pass (validation tests, dataclass tests, init tests)

- [x] **Step 3: Commit**

```bash
git add src/pipeline/stage1.py
git commit -m "feat: implement full render() pipeline in Stage1Pipeline"
```

---

### Task 5: Integration test with mocked voiceover and real ffmpeg

**Files:**
- Modify: `tests/test_stage1.py` (add integration tests)

- [x] **Step 1: Write the integration tests**

Add to `tests/test_stage1.py`:

```python
import subprocess
from unittest.mock import MagicMock

from tests.conftest import ffprobe_info, make_clip, requires_ffmpeg

from src.ffmpeg.transitions import TransitionEffect, TransitionType
from src.voiceover.elevenlabs_tts import VoiceoverGenerator, VoiceoverResult, WordTimestamp


def _make_silent_audio(path: Path, duration: float = 3.0) -> Path:
    """Generate a silent audio file via ffmpeg."""
    subprocess.run(
        [
            "ffmpeg", "-y", "-f", "lavfi", "-i",
            f"anullsrc=r=44100:cl=stereo",
            "-t", str(duration), "-c:a", "libmp3lame", str(path),
        ],
        capture_output=True, check=True,
    )
    return path


def _make_mock_voiceover(tmp_path: Path) -> MagicMock:
    """Create a VoiceoverGenerator mock with silent audio + fake timestamps."""
    audio_path = _make_silent_audio(tmp_path / "voiceover.mp3")
    timestamps = [
        WordTimestamp(word="hello", start_ms=0, end_ms=500),
        WordTimestamp(word="world", start_ms=500, end_ms=1000),
    ]
    mock = MagicMock(spec=VoiceoverGenerator)
    mock.generate.return_value = VoiceoverResult(
        audio_path=audio_path,
        duration_seconds=1.0,
        word_timestamps=timestamps,
    )
    mock.estimate_cost.return_value = 0.003
    return mock


@requires_ffmpeg
class TestRenderIntegration:
    def test_render_produces_output(self, tmp_path: Path) -> None:
        clip1 = make_clip(tmp_path / "clip1.mp4", "blue", duration=2)
        clip2 = make_clip(tmp_path / "clip2.mp4", "red", duration=2)
        mock_vo = _make_mock_voiceover(tmp_path)
        output = tmp_path / "output" / "final.mp4"

        pipeline = Stage1Pipeline(voiceover=mock_vo)
        brief = RenderBrief(
            script_text="hello world",
            clip_paths=[clip1, clip2],
            output_path=output,
        )
        result = pipeline.render(brief)

        assert result.output_path == output
        assert output.exists()
        assert output.stat().st_size > 0
        assert result.duration > 0
        assert result.voiceover_cost == 0.003
        assert result.render_time_seconds > 0

        mock_vo.generate.assert_called_once()
        mock_vo.estimate_cost.assert_called_once_with("hello world")

    def test_render_with_transition(self, tmp_path: Path) -> None:
        clip1 = make_clip(tmp_path / "clip1.mp4", "green", duration=2)
        clip2 = make_clip(tmp_path / "clip2.mp4", "yellow", duration=2)
        mock_vo = _make_mock_voiceover(tmp_path)
        output = tmp_path / "output" / "final.mp4"

        pipeline = Stage1Pipeline(voiceover=mock_vo)
        brief = RenderBrief(
            script_text="hello world",
            clip_paths=[clip1, clip2],
            transition=TransitionEffect(name=TransitionType.FADE, duration=0.5),
            output_path=output,
        )
        result = pipeline.render(brief)

        assert output.exists()
        # 2 + 2 - 0.5 = 3.5s expected (with tolerance for codec rounding)
        assert 3.0 < result.duration < 4.0

    def test_render_step_failure_context(self, tmp_path: Path) -> None:
        clip1 = make_clip(tmp_path / "clip1.mp4", "blue", duration=2)
        mock_vo = MagicMock(spec=VoiceoverGenerator)
        mock_vo.generate.side_effect = RuntimeError("API down")
        output = tmp_path / "output" / "final.mp4"

        pipeline = Stage1Pipeline(voiceover=mock_vo)
        brief = RenderBrief(
            script_text="hello world",
            clip_paths=[clip1],
            output_path=output,
        )
        with pytest.raises(RuntimeError, match="voiceover"):
            pipeline.render(brief)

    def test_render_cleans_temp_files(self, tmp_path: Path) -> None:
        clip1 = make_clip(tmp_path / "clip1.mp4", "blue", duration=2)
        clip2 = make_clip(tmp_path / "clip2.mp4", "red", duration=2)
        mock_vo = _make_mock_voiceover(tmp_path)
        output = tmp_path / "output" / "final.mp4"

        pipeline = Stage1Pipeline(voiceover=mock_vo)
        brief = RenderBrief(
            script_text="hello world",
            clip_paths=[clip1, clip2],
            output_path=output,
        )
        pipeline.render(brief)

        out_dir = output.parent
        tmp_files = [f for f in out_dir.iterdir() if f.name.startswith("_tmp_")]
        assert tmp_files == [], f"Temp files not cleaned up: {tmp_files}"
```

- [x] **Step 2: Run integration tests**

Run: `poetry run pytest tests/test_stage1.py::TestRenderIntegration -v`
Expected: 4 PASSED

- [x] **Step 3: Run full test suite**

Run: `poetry run pytest -v`
Expected: All tests pass (existing + new)

- [x] **Step 4: Commit**

```bash
git add tests/test_stage1.py
git commit -m "test: add Stage1Pipeline integration tests with mocked voiceover"
```

---

### Task 6: Update documentation

**Files:**
- Modify: `docs/ARCHITECTURE.md`
- Modify: `docs/superpowers/specs/2026-03-18-stage1-pipeline-design.md` (status → Implemented)

- [x] **Step 1: Update ARCHITECTURE.md**

Update the pipeline section from "Skeleton -- not yet implemented" to implemented status with key class descriptions. Add `src/pipeline/stage1.py` and `tests/test_stage1.py` to key files table. Update the testing coverage section.

- [x] **Step 2: Update spec status**

Change `**Status:** Draft (2026-03-18)` to `**Status:** Implemented (2026-03-18)`.

- [x] **Step 3: Commit**

```bash
git add docs/ARCHITECTURE.md docs/superpowers/specs/2026-03-18-stage1-pipeline-design.md
git commit -m "docs: update architecture and spec for Stage1Pipeline"
```
