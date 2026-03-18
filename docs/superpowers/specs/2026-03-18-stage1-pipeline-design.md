# Stage1 Pipeline Design

**Status:** Implemented (2026-03-18)

## Summary

`Stage1Pipeline` in `src/pipeline/stage1.py` — an orchestrator that wires together `VideoComposer`, `VoiceoverGenerator`, and `CaptionGenerator` into a single `render()` call. Takes a `RenderBrief` (clips, script, style options) and produces a final video with voiceover audio and burned-in subtitles.

## Data Model

```python
@dataclass
class RenderBrief:
    script_text: str
    clip_paths: list[Path]
    voice_id: str = "default"
    caption_style: CaptionStyle = field(default_factory=CaptionStyle)
    resolution: tuple[int, int] = (1080, 1920)
    transition: TransitionEffect | None = None
    output_path: Path = Path("output/final.mp4")
```

```python
@dataclass
class RenderResult:
    output_path: Path
    duration: float
    voiceover_cost: float
    render_time_seconds: float
```

- `duration` is the final video duration in seconds, obtained via `ffprobe` after the last step.
- `voiceover_cost` comes from `VoiceoverGenerator.estimate_cost(script_text)`.
- `render_time_seconds` is wall-clock time for the entire `render()` call.

## Class: Stage1Pipeline

### Constructor

```python
def __init__(
    self,
    composer: VideoComposer | None = None,
    voiceover: VoiceoverGenerator | None = None,
    captions: CaptionGenerator | None = None,
) -> None:
```

Creates default instances if `None`. This allows injecting mocks for testing.

### render()

```python
def render(self, brief: RenderBrief) -> RenderResult:
```

**Flow:**

1. **Validate** — `brief.clip_paths` must be non-empty; all paths must exist. `brief.script_text` must be non-empty. Raise `ValueError` on violations.
2. **Compose video** — `self.composer.compose(brief.clip_paths, tmp_composed, resolution=brief.resolution, transitions=brief.transition)`. Output goes to a temp file in `brief.output_path.parent`.
3. **Generate voiceover** — `self.voiceover.generate(text=brief.script_text, voice_id=brief.voice_id, output_path=tmp_voiceover)`. Returns `VoiceoverResult` with `audio_path` and `word_timestamps`.
4. **Generate captions** — `ass_content = self.captions.generate(vo_result.word_timestamps, style=brief.caption_style)` returns ASS string. Then `self.captions.save(ass_content, tmp_ass)` writes it to a temp `.ass` file.
5. **Mix audio** — `self.composer.mix_audio(tmp_composed, vo_result.audio_path, tmp_mixed)`. Overlays voiceover onto composed video (which has no audio after xfade).
6. **Burn subtitles** — `self.composer.burn_subtitles(tmp_mixed, tmp_ass, brief.output_path)`. Burns ASS subtitles into final output.
7. **Collect results** — Probe final video duration via `ffprobe` subprocess call (standalone `_probe_duration(path)` helper in `stage1.py`, not reusing `VideoComposer`'s private method). Compute cost via `self.voiceover.estimate_cost(brief.script_text)`. Measure elapsed wall-clock time. Return `RenderResult`.

**Output directory:** `render()` creates `brief.output_path.parent` if it doesn't exist (via `mkdir(parents=True, exist_ok=True)`) before creating any temp files.

**Temp file strategy:** All intermediate files use `_tmp_` prefix in `brief.output_path.parent` directory. They are cleaned up after successful render. On failure, they remain for debugging.

**Logging:** Each step logs start and elapsed time:
```
Stage1Pipeline | compose: 4.2s
Stage1Pipeline | voiceover: 2.1s
Stage1Pipeline | captions: 0.0s
Stage1Pipeline | mix_audio: 0.8s
Stage1Pipeline | burn_subtitles: 3.5s
Stage1Pipeline | total: 10.6s
```

**Error handling:** If any step fails, raise `RuntimeError` with the step name and original exception chained:
```python
raise RuntimeError(f"Stage1 failed at step '{step_name}'") from exc
```

## New VideoComposer Methods

Two methods added to `src/ffmpeg/composer.py`, extracted from `try_full_pipeline.py`'s standalone functions.

### mix_audio()

```python
def mix_audio(self, video: Path, audio: Path, output: Path) -> Path:
```

Overlays audio onto a video file (replacing any existing audio).

**ffmpeg command:**
```
ffmpeg -y -i <video> -i <audio> -c:v copy -c:a aac -ar 44100 -shortest <output>
```

- `-c:v copy` — no re-encode of video stream.
- `-c:a aac -ar 44100` — encode audio as AAC at 44.1kHz.
- `-shortest` — stop when the shorter stream ends.
- Creates parent directories of `output`.
- Returns `output` path.
- Raises `RuntimeError` on non-zero exit code with stderr.

### burn_subtitles()

```python
def burn_subtitles(self, video: Path, ass_file: Path, output: Path) -> Path:
```

Burns ASS subtitles into video using ffmpeg's `ass` filter. Requires ffmpeg compiled with libass.

**ffmpeg command:**
```
ffmpeg -y -i <video> -vf ass=<ass_file> -c:v libx264 -preset medium -crf 23 -c:a copy <output>
```

- `-vf ass=<path>` — applies ASS subtitle filter.
- `-c:v libx264 -preset medium -crf 23` — re-encodes video (necessary for filter).
- `-c:a copy` — passes audio through unchanged.
- Creates parent directories of `output`.
- Returns `output` path.
- Raises `RuntimeError` on non-zero exit code with stderr.

## File Structure

- `src/pipeline/stage1.py` — `RenderBrief`, `RenderResult`, `Stage1Pipeline`
- `src/pipeline/__init__.py` — re-exports `Stage1Pipeline`, `RenderBrief`, `RenderResult`
- `src/ffmpeg/composer.py` — add `mix_audio()` and `burn_subtitles()` methods
- `tests/test_stage1.py` — integration test

## Dependencies

No new dependencies. Uses existing modules: `VideoComposer`, `VoiceoverGenerator`, `CaptionGenerator`, and `subprocess` (via VideoComposer).

## Tests (`tests/test_stage1.py`)

Integration test with mocked voiceover but real ffmpeg. Uses existing `make_clip` helper function and `requires_ffmpeg` marker from `conftest.py`.

**Test setup:**
- Generate 2 dummy clips via `make_clip` helper (2s each, different colors).
- Create a mock `VoiceoverGenerator` that returns a pre-made silent audio file (generated via ffmpeg `anullsrc`) and fake `WordTimestamp` list.
- Use real `VideoComposer` and `CaptionGenerator`.

**Tests:**

1. **test_render_produces_output** — Full pipeline with mocked voiceover. Asserts:
   - Output file exists and is > 0 bytes.
   - `RenderResult.output_path` matches `brief.output_path`.
   - `RenderResult.duration` is > 0.
   - `RenderResult.voiceover_cost` is > 0.
   - `RenderResult.render_time_seconds` is > 0.

2. **test_render_with_transition** — Same as above but with `TransitionEffect(name=TransitionType.FADE, duration=0.5)`. Asserts output exists. Duration should be approximately `sum(clip_durations) - transition_duration` (e.g., 2+2-0.5 = 3.5s ± tolerance).

3. **test_render_empty_clips_raises** — `clip_paths=[]` raises `ValueError`.

4. **test_render_empty_script_raises** — `script_text=""` raises `ValueError`.

5. **test_render_missing_clip_raises** — Non-existent clip path raises `ValueError`.

6. **test_render_step_failure_context** — Mock voiceover that raises an exception. Assert `RuntimeError` message contains the step name `"voiceover"`.

**Mock voiceover helper:**
```python
def _make_silent_audio(path: Path, duration: float = 3.0) -> Path:
    """Generate a silent audio file via ffmpeg."""
    subprocess.run([
        "ffmpeg", "-y", "-f", "lavfi", "-i",
        f"anullsrc=r=44100:cl=stereo",
        "-t", str(duration), "-c:a", "libmp3lame", str(path),
    ], capture_output=True, check=True)
    return path

def _make_mock_voiceover(tmp_path: Path) -> VoiceoverGenerator:
    """Create a VoiceoverGenerator mock that returns silent audio + fake timestamps."""
    audio_path = _make_silent_audio(tmp_path / "voiceover.mp3")
    timestamps = [
        WordTimestamp("hello", 0, 500),
        WordTimestamp("world", 500, 1000),
    ]
    mock = MagicMock(spec=VoiceoverGenerator)
    mock.generate.return_value = VoiceoverResult(
        audio_path=audio_path,
        duration_seconds=1.0,
        word_timestamps=timestamps,
    )
    mock.estimate_cost.return_value = 0.003
    return mock
```
